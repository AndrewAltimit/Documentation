---
layout: docs
title: "Cybersecurity: Foundations & Research"
description: "What a security proof does and does not promise, how proofs compose, and where the research is moving: multi-party computation, verified code, transparency logs and AI."
permalink: /docs/technology/cybersecurity/operations-and-response.html
---

"Is it secure?" has no answer until you say what an attacker may do and what counts as a win. This page explains how cryptographers make the question precise, how to read the resulting theorems as an engineer (including the numbers in them), and how proofs about parts become proofs about systems. The second half covers research that has reached production: computing on data nobody reveals, machine-checked implementations, public logs that replace trust, and AI on both sides. The full mathematical treatment is in [Advanced Cryptography](../../advanced/cryptography/).

This page once also covered day-to-day operations. Those now have their own guides: [Security Operations](security-operations.html), [Incident Response & Forensics](incident-response.html) and [Compliance & Governance](compliance-and-governance.html).

## Formal Security: Proving Systems Safe

### Security Games: Defining What "Secure" Means

A definition is a game between a **challenger**, who runs the scheme, and an **adversary**, who is any efficient program at all. For encryption the standard game is **IND-CPA**, indistinguishability under chosen-plaintext attack:

1. The challenger picks a random key.
2. The adversary may ask for encryptions of any messages it likes.
3. It submits two messages of equal length, $m_0$ and $m_1$. The challenger flips a coin $b$ and returns an encryption of $m_b$.
4. After more queries if it wants them, the adversary guesses $b$.

Guessing blindly wins half the time, so what counts is the **advantage**, the distance from a coin flip:

$$
\mathrm{Adv}(\mathcal{A}) = \left\lvert \Pr[\text{guess} = b] - \tfrac{1}{2} \right\rvert
$$

The game looks generous to the attacker, and that is the point. If an adversary who chose both messages cannot tell them apart, then a real eavesdropper who knows less cannot learn even one bit about either.

**Worked example: ECB fails in one move.** Submit $m_0$ = two identical blocks and $m_1$ = two different blocks. ECB encrypts equal blocks to equal blocks, so look at whether the two halves of the ciphertext match. This wins every time, for an advantage of $\tfrac12$, the maximum, without touching AES.

```python
import os, secrets
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

def encrypt(key, msg, mode):
    m = modes.ECB() if mode == "ECB" else modes.CTR(os.urandom(16))
    enc = Cipher(algorithms.AES(key), m).encryptor()
    return enc.update(msg) + enc.finalize()

def play(mode):
    key, b = os.urandom(16), secrets.randbelow(2)
    m0, m1 = b"A" * 32, b"A" * 16 + b"B" * 16          # chosen by the adversary
    c = encrypt(key, [m0, m1][b], mode)
    guess = 0 if c[:16] == c[16:32] else 1             # the whole attack
    return guess == b

for mode in ("ECB", "CTR"):
    wins = sum(play(mode) for _ in range(10_000))
    print(mode, wins / 10_000)                         # ECB 1.0, CTR about 0.5
```

The same template defines the other goals. Only the attacker's powers and the winning condition change:

| Notion | The adversary may | It wins by |
|--------|-------------------|------------|
| IND-CPA | encrypt anything | telling two encryptions apart |
| IND-CCA2 | also decrypt anything except the challenge | the same; this models servers that react to bad ciphertexts |
| EUF-CMA | obtain signatures or tags on chosen messages | producing a valid one on any new message |
| PRF security | query a box | telling the keyed function from a truly random one |

Padding-oracle attacks are what the gap between the first two rows looks like in practice: CBC with random IVs is IND-CPA secure, but a server that answers "bad padding" hands the attacker a piece of the decryption oracle.

### Reductions and what they cost

A proof does not show that breaking the scheme is impossible. It shows a **reduction**: any program that breaks the scheme can be turned into a program that solves a problem we believe is hard, such as distinguishing AES from a random permutation. The theorem comes with an inequality, and the inequality is what an engineer should read. For CBC encryption of $q$ blocks with an $n$-bit block cipher it is roughly

$$
\mathrm{Adv}_{\text{CBC}} \;\le\; \mathrm{Adv}_{\text{cipher}} + \frac{q^2}{2^{\,n}} .
$$

The first term is about AES. The second is a birthday bound that no key length improves: after about $2^{n/2}$ blocks, two ciphertext blocks are likely to match.

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Log-log plot of the probability of a block collision against data encrypted under one key, for 64-bit and 128-bit block ciphers">
  <path class="grid" d="M70 30V250"/>
  <text class="t2" x="70" y="270" text-anchor="middle">1 MiB</text>
  <path class="grid" d="M190 30V250"/>
  <text class="t2" x="190" y="270" text-anchor="middle">1 GiB</text>
  <path class="grid" d="M310 30V250"/>
  <text class="t2" x="310" y="270" text-anchor="middle">1 TiB</text>
  <path class="grid" d="M430 30V250"/>
  <text class="t2" x="430" y="270" text-anchor="middle">1 PiB</text>
  <path class="grid" d="M550 30V250"/>
  <text class="t2" x="550" y="270" text-anchor="middle">1 EiB</text>
  <path class="grid" d="M670 30V250"/>
  <text class="t2" x="670" y="270" text-anchor="middle">1 ZiB</text>
  <path class="grid" d="M70 30H670"/>
  <text class="t2" x="64" y="34" text-anchor="end">1</text>
  <path class="grid" d="M70 85H670"/>
  <text class="t2" x="64" y="89" text-anchor="end">0.001</text>
  <path class="grid" d="M70 140H670"/>
  <text class="t2" x="64" y="144" text-anchor="end">10⁻⁶</text>
  <path class="grid" d="M70 195H670"/>
  <text class="t2" x="64" y="199" text-anchor="end">10⁻⁹</text>
  <path class="grid" d="M70 250H670"/>
  <text class="t2" x="64" y="254" text-anchor="end">10⁻¹²</text>
  <path class="s2" d="M70.0 201.1L73.0 198.3L76.0 195.6L79.0 192.8L82.0 190.0L85.0 187.3L88.0 184.5L91.0 181.8L94.0 179.0L97.0 176.3L100.0 173.5L103.0 170.7L106.0 168.0L109.0 165.2L112.0 162.5L115.0 159.7L118.0 156.9L121.0 154.2L124.0 151.4L127.0 148.7L130.0 145.9L133.0 143.1L136.0 140.4L139.0 137.6L142.0 134.9L145.0 132.1L148.0 129.3L151.0 126.6L154.0 123.8L157.0 121.1L160.0 118.3L163.0 115.5L166.0 112.8L169.0 110.0L172.0 107.3L175.0 104.5L178.0 101.7L181.0 99.0L184.0 96.2L187.0 93.5L190.0 90.7L193.0 88.0L196.0 85.2L199.0 82.4L202.0 79.7L205.0 76.9L208.0 74.2L211.0 71.4L214.0 68.7L217.0 65.9L220.0 63.2L223.0 60.4L226.0 57.7L229.0 55.0L232.0 52.3L235.0 49.7L238.0 47.0L241.0 44.5L244.0 42.0L247.0 39.6L250.0 37.4L253.0 35.4L256.0 33.7L259.0 32.2L262.0 31.2L265.0 30.5L268.0 30.1L271.0 30.0L274.0 30.0L277.0 30.0L280.0 30.0L283.0 30.0L286.0 30.0L289.0 30.0L292.0 30.0L295.0 30.0L298.0 30.0L301.0 30.0L304.0 30.0L307.0 30.0L310.0 30.0L313.0 30.0L316.0 30.0L319.0 30.0L322.0 30.0L325.0 30.0L328.0 30.0L331.0 30.0L334.0 30.0L337.0 30.0L340.0 30.0L343.0 30.0L346.0 30.0L349.0 30.0L352.0 30.0L355.0 30.0L358.0 30.0L361.0 30.0L364.0 30.0L367.0 30.0L370.0 30.0L373.0 30.0L376.0 30.0L379.0 30.0L382.0 30.0L385.0 30.0L388.0 30.0L391.0 30.0L394.0 30.0L397.0 30.0L400.0 30.0L403.0 30.0L406.0 30.0L409.0 30.0L412.0 30.0L415.0 30.0L418.0 30.0L421.0 30.0L424.0 30.0L427.0 30.0L430.0 30.0L433.0 30.0L436.0 30.0L439.0 30.0L442.0 30.0L445.0 30.0L448.0 30.0L451.0 30.0L454.0 30.0L457.0 30.0L460.0 30.0L463.0 30.0L466.0 30.0L469.0 30.0L472.0 30.0L475.0 30.0L478.0 30.0L481.0 30.0L484.0 30.0L487.0 30.0L490.0 30.0L493.0 30.0L496.0 30.0L499.0 30.0L502.0 30.0L505.0 30.0L508.0 30.0L511.0 30.0L514.0 30.0L517.0 30.0L520.0 30.0L523.0 30.0L526.0 30.0L529.0 30.0L532.0 30.0L535.0 30.0L538.0 30.0L541.0 30.0L544.0 30.0L547.0 30.0L550.0 30.0L553.0 30.0L556.0 30.0L559.0 30.0L562.0 30.0L565.0 30.0L568.0 30.0L571.0 30.0L574.0 30.0L577.0 30.0L580.0 30.0L583.0 30.0L586.0 30.0L589.0 30.0L592.0 30.0L595.0 30.0L598.0 30.0L601.0 30.0L604.0 30.0L607.0 30.0L610.0 30.0L613.0 30.0L616.0 30.0L619.0 30.0L622.0 30.0L625.0 30.0L628.0 30.0L631.0 30.0L634.0 30.0L637.0 30.0L640.0 30.0L643.0 30.0L646.0 30.0L649.0 30.0L652.0 30.0L655.0 30.0L658.0 30.0L661.0 30.0L664.0 30.0L667.0 30.0L670.0 30.0"/>
  <path class="s1" d="M415.0 248.0L418.0 245.2L421.0 242.5L424.0 239.7L427.0 237.0L430.0 234.2L433.0 231.4L436.0 228.7L439.0 225.9L442.0 223.2L445.0 220.4L448.0 217.6L451.0 214.9L454.0 212.1L457.0 209.4L460.0 206.6L463.0 203.8L466.0 201.1L469.0 198.3L472.0 195.6L475.0 192.8L478.0 190.0L481.0 187.3L484.0 184.5L487.0 181.8L490.0 179.0L493.0 176.3L496.0 173.5L499.0 170.7L502.0 168.0L505.0 165.2L508.0 162.5L511.0 159.7L514.0 156.9L517.0 154.2L520.0 151.4L523.0 148.7L526.0 145.9L529.0 143.1L532.0 140.4L535.0 137.6L538.0 134.9L541.0 132.1L544.0 129.3L547.0 126.6L550.0 123.8L553.0 121.1L556.0 118.3L559.0 115.5L562.0 112.8L565.0 110.0L568.0 107.3L571.0 104.5L574.0 101.7L577.0 99.0L580.0 96.2L583.0 93.5L586.0 90.7L589.0 88.0L592.0 85.2L595.0 82.4L598.0 79.7L601.0 76.9L604.0 74.2L607.0 71.4L610.0 68.7L613.0 65.9L616.0 63.2L619.0 60.4L622.0 57.7L625.0 55.0L628.0 52.3L631.0 49.7L634.0 47.0L637.0 44.5L640.0 42.0L643.0 39.6L646.0 37.4L649.0 35.4L652.0 33.7L655.0 32.2L658.0 31.2L661.0 30.5L664.0 30.1L667.0 30.0L670.0 30.0"/>
  <circle class="f2" cx="250" cy="37.4266" r="5"/>
  <text x="262" y="59.4266">32 GiB: 39%</text>
  <text class="th" x="114" y="92" text-anchor="middle">64-bit blocks</text>
  <text class="t2" x="114" y="110" text-anchor="middle">(3DES, Blowfish)</text>
  <text class="th" x="478" y="130" text-anchor="end">128-bit blocks</text>
  <text class="t2" x="478" y="148" text-anchor="end">(AES)</text>
  <text class="t2" x="370" y="292" text-anchor="middle">data encrypted under one key</text>
  <text class="t2" x="70" y="18">probability that two ciphertext blocks collide</text>
</svg>
<figcaption>The birthday term of the CBC security bound, computed for both block sizes. A collision reveals the XOR of two plaintext blocks. The proof predicted the failure of 64-bit ciphers long before the Sweet32 attack (2016) demonstrated it on HTTPS.</figcaption>
</figure>

For a 64-bit cipher, 32 GiB under one key already gives a 39% chance. For AES the same probability needs hundreds of exbibytes. This is why protocols limit how much data one key may protect, and why "the proof is asymptotic" is a reason to look up the concrete bound.

> **What a proof leaves out.** It covers the attacker in the game, the assumption, and the scheme as written. It says nothing about timing leaks, bad random numbers, reused nonces, stolen keys, or code that does not match the paper. Most real failures are on that list; see [Common Failure Modes](cryptography.html#common-failure-modes).
{: .warning }

### Universal Composability: Building Secure Systems

A scheme proved secure alone can fail in company. Two protocols that share a key, or one that feeds another's output back in, can create an oracle that neither proof considered. **Universal composability (UC)**, introduced by Ran Canetti in 2001, gives definitions that survive any surroundings.

The method is to compare the protocol with an ideal. Describe a trusted party $\mathcal{F}$ that simply does the job: takes the inputs, returns the output, leaks only what you allow. Then require that nobody can tell the protocol from the ideal.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 256" role="img" aria-label="The environment interacts either with a real protocol and adversary or with a trusted party and a simulator, and must tell which">
  <defs><marker id="uc-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="hot" x="170" y="8" width="380" height="40" rx="5"/>
  <text x="360" y="33" text-anchor="middle">Environment Z: picks inputs, sees outputs, outputs one bit</text>
  <rect class="box" x="10" y="78" width="330" height="170" rx="8"/>
  <text class="th" x="175" y="100" text-anchor="middle">Real world</text>
  <rect class="box" x="380" y="78" width="330" height="170" rx="8"/>
  <text class="th" x="545" y="100" text-anchor="middle">Ideal world</text>
  <path class="edge" d="M250 48L200 76" marker-end="url(#uc-a)"/>
  <path class="edge" d="M470 48L520 76" marker-end="url(#uc-a)"/>
  <rect class="w1" x="30" y="124" width="130" height="46" rx="5"/>
  <text x="95" y="144" text-anchor="middle">Parties run</text>
  <text x="95" y="161" text-anchor="middle">the protocol π</text>
  <rect class="w2" x="200" y="124" width="120" height="46" rx="5"/>
  <text x="260" y="152" text-anchor="middle">Adversary A</text>
  <path class="edge" d="M162 147H196" marker-end="url(#uc-a)"/>
  <rect class="w3" x="400" y="124" width="130" height="46" rx="5"/>
  <text x="465" y="144" text-anchor="middle">Trusted party F</text>
  <text class="t2" x="465" y="161" text-anchor="middle">computes result</text>
  <rect class="w4" x="570" y="124" width="120" height="46" rx="5"/>
  <text x="630" y="144" text-anchor="middle">Simulator S</text>
  <text class="t2" x="630" y="161" text-anchor="middle">fakes A's view</text>
  <path class="edge" d="M532 147H566" marker-end="url(#uc-a)"/>
  <text class="t2" x="175" y="200" text-anchor="middle">messages, corruptions, timing</text>
  <text class="t2" x="175" y="220" text-anchor="middle">all follow from the real protocol</text>
  <text class="t2" x="545" y="200" text-anchor="middle">S learns only what F leaks on purpose</text>
  <text class="t2" x="545" y="220" text-anchor="middle">(for example, a message length)</text>
</svg>
<figcaption>The protocol is secure if no efficient Z can tell the two boxes apart. Whatever the adversary achieves on the left, a simulator achieves on the right knowing only what the trusted party is allowed to leak.</figcaption>
</figure>

$$
\forall \mathcal{A}\ \exists \mathcal{S}\ \forall \mathcal{Z}: \quad
\mathrm{REAL}_{\pi,\mathcal{A},\mathcal{Z}} \ \approx_c\ \mathrm{IDEAL}_{\mathcal{F},\mathcal{S},\mathcal{Z}}
$$

Here $\pi$ is the protocol, $\mathcal{A}$ the adversary, $\mathcal{S}$ the simulator, $\mathcal{Z}$ the environment, and $\approx_c$ means no efficient program can tell the difference. Because $\mathcal{Z}$ stands for *everything else running at the same time*, the **composition theorem** follows: design a larger system as if it called the trusted party, then replace each call with the real protocol, and security carries over.

The demand is strict. Commitments and general zero-knowledge proofs, for example, cannot be UC-secure between two parties without some setup such as a common reference string.

### From paper to machine-checked code

The gap between a proof and the running program has narrowed considerably:

- **Protocol verification.** Tools such as Tamarin and ProVerif explore every interleaving of messages under an active attacker. TLS 1.3 was analyzed this way while it was still a draft, and the findings changed the design.
- **Verified implementations.** HACL\* (used in Firefox's NSS and in CPython's `hashlib`) and fiat-crypto (used in BoringSSL) generate C code with a machine-checked proof that it computes the specified mathematics.
- **Verified systems.** The seL4 microkernel has a proof that its C code implements its specification.

These proofs too rest on assumptions about compilers, hardware and the specification itself. They move the risk to fewer, clearer places.

## Research Frontiers

### Secure Multi-Party Computation

Several parties want the result of a computation without showing anyone their input: hospitals comparing outcomes, banks looking for shared fraud patterns, or the original example, Yao's two millionaires who want to know who is richer. **Secure multi-party computation (MPC)** does this with no trusted third party. Addition shows the idea.

<figure class="fig fig--small">
<svg viewBox="0 0 620 304" role="img" aria-label="Additive secret sharing of three salaries: each input is split into three random shares, columns are summed and only the column sums are published">
  <defs><marker id="mpc-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="100" y="20" text-anchor="middle">private input</text>
  <text class="th" x="260" y="20" text-anchor="middle">share for Ana</text>
  <text class="th" x="390" y="20" text-anchor="middle">share for Ben</text>
  <text class="th" x="520" y="20" text-anchor="middle">share for Cai</text>
  <rect class="w2" x="30" y="34" width="140" height="38" rx="5"/>
  <text x="100" y="58" text-anchor="middle">Ana: 52</text>
  <rect class="box" x="205" y="34" width="110" height="38" rx="5"/>
  <text class="tm" x="260" y="58" text-anchor="middle">417</text>
  <rect class="box" x="335" y="34" width="110" height="38" rx="5"/>
  <text class="tm" x="390" y="58" text-anchor="middle">802</text>
  <rect class="box" x="465" y="34" width="110" height="38" rx="5"/>
  <text class="tm" x="520" y="58" text-anchor="middle">833</text>
  <rect class="w2" x="30" y="84" width="140" height="38" rx="5"/>
  <text x="100" y="108" text-anchor="middle">Ben: 71</text>
  <rect class="box" x="205" y="84" width="110" height="38" rx="5"/>
  <text class="tm" x="260" y="108" text-anchor="middle">95</text>
  <rect class="box" x="335" y="84" width="110" height="38" rx="5"/>
  <text class="tm" x="390" y="108" text-anchor="middle">310</text>
  <rect class="box" x="465" y="84" width="110" height="38" rx="5"/>
  <text class="tm" x="520" y="108" text-anchor="middle">666</text>
  <rect class="w2" x="30" y="134" width="140" height="38" rx="5"/>
  <text x="100" y="158" text-anchor="middle">Cai: 60</text>
  <rect class="box" x="205" y="134" width="110" height="38" rx="5"/>
  <text class="tm" x="260" y="158" text-anchor="middle">748</text>
  <rect class="box" x="335" y="134" width="110" height="38" rx="5"/>
  <text class="tm" x="390" y="158" text-anchor="middle">529</text>
  <rect class="box" x="465" y="134" width="110" height="38" rx="5"/>
  <text class="tm" x="520" y="158" text-anchor="middle">783</text>
  <path class="edge" d="M260 174V200" marker-end="url(#mpc-a)"/>
  <rect class="w1" x="205" y="204" width="110" height="38" rx="5"/>
  <text class="tm" x="260" y="228" text-anchor="middle">260</text>
  <path class="edge" d="M390 174V200" marker-end="url(#mpc-a)"/>
  <rect class="w1" x="335" y="204" width="110" height="38" rx="5"/>
  <text class="tm" x="390" y="228" text-anchor="middle">641</text>
  <path class="edge" d="M520 174V200" marker-end="url(#mpc-a)"/>
  <rect class="w1" x="465" y="204" width="110" height="38" rx="5"/>
  <text class="tm" x="520" y="228" text-anchor="middle">282</text>
  <text class="t2" x="100" y="222" text-anchor="middle">each party adds the</text>
  <text class="t2" x="100" y="239" text-anchor="middle">column it received</text>
  <text class="th" x="30" y="272">Published: 260 + 641 + 282 = 1183</text>
  <text class="th" x="30" y="294">1183 mod 1000 = 183 = 52 + 71 + 60</text>
</svg>
<figcaption>Three people compute the sum of their salaries (in thousands). Each row of shares is random and adds up to the input modulo 1000. Each party sees only one column, which is uniformly random on its own.</figcaption>
</figure>

```python
import secrets
M = 1000                       # modulus: must exceed any possible result

def share(x, n):
    r = [secrets.randbelow(M) for _ in range(n - 1)]
    return r + [(x - sum(r)) % M]

salaries = [52, 71, 60]
shares = [share(x, 3) for x in salaries]                  # row i is sent out by person i
columns = [sum(row[j] for row in shares) % M for j in range(3)]
print(sum(columns) % M)                                   # 183
```

Addition is free because the shares add. Multiplication needs interaction, and that is where the cost lies. The two main families are **garbled circuits**, where one party encrypts a Boolean circuit gate by gate and the other evaluates it blind (few rounds, much data; [worked example with code](cryptography.html#garbled-circuits-and-oblivious-transfer)), and **secret-sharing protocols** in the GMW and BGW line (little data, a round trip per layer of multiplications). A related threshold scheme, in which any $k$ of $n$ shares suffice, is [Shamir's secret sharing](cryptography.html#shamirs-secret-sharing).

Two cautions apply. Protocols secure against **semi-honest** parties, who follow the rules but take notes, are much cheaper than those secure against **malicious** ones, so check which you are being sold. And MPC protects the *inputs*, not what the *output* reveals: if Ana and Ben subtract their salaries from the total, they learn Cai's. Limiting that leak is the job of differential privacy.

MPC is in production for threshold signing in cryptocurrency custody, private set intersection, and privacy-preserving measurement.

### Differential Privacy

**Differential privacy** answers the question MPC leaves open: how much does a published result reveal about one person? It adds calibrated noise so that every result is almost equally likely with or without any individual's record, within a factor $e^{\varepsilon}$. The US Census Bureau used it for the 2020 census. The definition, the Laplace mechanism, budgets and code are in [Privacy Engineering](privacy-engineering.html#differential-privacy-in-practice).

### Blockchain Security

Strip away the currency and a blockchain combines two separable ideas.

**A tamper-evident log.** Each entry commits to the hash of what came before, so changing history changes every later hash. This needs no mining, only a few independent parties who compare what they were shown. Certificate Transparency, Sigstore's Rekor and the Go module checksum database are all logs of this kind, and they are probably the most useful security export of the field. They do not prevent a bad entry. They ensure that somebody can see it.

**Agreement among strangers.** Deciding *which* log is the real one, with liars among the participants, is **Byzantine consensus**. With $n$ known participants and no timing guarantees, agreement is possible only if fewer than a third are faulty ($n \ge 3f + 1$). To see why, suppose $f$ nodes are silent, so you must act on $n - f$ replies. Up to $f$ of *those* may be liars, and the honest ones must still outnumber them: $n - 2f > f$. When anyone can join under many names, counting nodes means nothing, so open systems count something scarce: computation in proof of work, staked capital in proof of stake. Safety then depends on economics as well as mathematics.

A ledger's integrity does not extend to the programs on it. Reentrancy bugs, manipulated price feeds and stolen signing keys have caused losses in the hundreds of millions of dollars, all faithfully recorded.

### The Quantum Threat

A large fault-tolerant quantum computer would break RSA, Diffie–Hellman and elliptic curves, but not AES or SHA-2. In the terms used above, the reductions still hold and the *assumption* fails. Estimates of the machine required keep falling, and traffic recorded today can be decrypted later. Standards, deadlines and a migration plan are in [Cryptography: The Quantum Threat](cryptography.html#the-quantum-threat-why-we-need-new-cryptography).

### AI: Both Sword and Shield

Three topics are often run together under "AI security":

- **AI for defense.** Models summarize alerts, draft queries, and find bugs. The gain is speed. The risk is a fluent, wrong summary that closes a real incident, so keep the evidence one click away and measure the miss rate, not only the time saved.
- **AI for attack.** Convincing text, cloned voices and code analysis are cheap, which removes the old cues for spotting a lure and shortens the time between a patch and an exploit. The defenses are procedural and structural: call-backs, phishing-resistant login, faster patching.
- **Attacks on AI.** Models can be fooled, poisoned, copied, or steered by instructions hidden in the data they read. See [Machine Learning Under Attack](attacks-and-defense.html#machine-learning-under-attack) and [LLM and agentic application security](application-and-cloud-security.html#llm-and-agentic-application-security).

The third is still an open problem in the sense of this page. For SQL injection we have a construction (bound parameters) that provably separates code from data. For language models no such separation exists yet, so the guarantees have to come from the system around the model.

## See also

- [Advanced Cryptography](../../advanced/cryptography/): the formal definitions and proofs in full
- [Cryptography](cryptography.html): the schemes themselves, TLS and post-quantum migration
- [Privacy Engineering](privacy-engineering.html): differential privacy and data minimization in practice
- [Security Operations](security-operations.html): running the defense day to day
