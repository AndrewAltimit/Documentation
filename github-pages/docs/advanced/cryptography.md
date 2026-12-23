---
layout: docs
title: "Theory of Cryptography"
description: "What it means to prove a cipher secure, the problems those proofs rest on, and what quantum computers change."
permalink: /docs/advanced/cryptography/
---

Nobody can prove that a practical cipher is unbreakable. What can be proved is conditional: if one well-studied problem is hard, then no efficient attack on the scheme exists, because the attack could be converted into a solver for that problem. The conversion is called a **reduction**, and it is the main tool of modern cryptography.

This page develops that method, the primitives and assumptions it connects, the standard security definitions, and zero-knowledge proofs. It ends with post-quantum cryptography: what breaks, what replaces it, and where the transition stands in December 2026. It assumes probability, modular arithmetic, linear algebra and the idea of a polynomial-time reduction ([Computational Complexity](../complexity-theory/)). For using TLS, password hashes and key management correctly, see [Applied Cryptography](../../technology/cybersecurity/cryptography.html).

## The logical structure

A single primitive, the **one-way function**, is enough for the whole symmetric world: pseudorandom generators, pseudorandom functions, MACs, commitments, and even digital signatures. Public-key encryption and key exchange seem to need more, namely a *trapdoor* or algebraic structure, so they rest on specific problems such as factoring, discrete logarithms, or Learning With Errors. Shor's algorithm breaks the first two on a large quantum computer; the post-quantum replacements rest on lattices, codes, and hash functions.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 350" role="img" aria-label="Map of assumptions: a one-way function gives all symmetric primitives, commitments and hash-based signatures; factoring, discrete logarithms, lattices and codes give public-key schemes">
<defs><marker id="cr-map" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text x="20" y="20" class="th">From any one-way function</text>
<rect class="hot" x="20" y="36" width="118" height="40" rx="5"/>
<text x="79" y="61" class="t2" text-anchor="middle">one-way function</text>
<rect class="box" x="180" y="36" width="118" height="40" rx="5"/>
<text x="239" y="53" class="t2" text-anchor="middle">pseudorandom</text>
<text x="239" y="69" class="t2" text-anchor="middle">generator</text>
<rect class="box" x="340" y="36" width="118" height="40" rx="5"/>
<text x="399" y="53" class="t2" text-anchor="middle">pseudorandom</text>
<text x="399" y="69" class="t2" text-anchor="middle">function</text>
<rect class="box" x="500" y="36" width="200" height="40" rx="5"/>
<text x="600" y="53" class="t2" text-anchor="middle">encryption, MACs,</text>
<text x="600" y="69" class="t2" text-anchor="middle">authenticated encryption</text>
<path class="edge" d="M138 56H176" marker-end="url(#cr-map)"/>
<path class="edge" d="M298 56H336" marker-end="url(#cr-map)"/>
<path class="edge" d="M458 56H496" marker-end="url(#cr-map)"/>
<rect class="box" x="180" y="92" width="278" height="30" rx="5"/>
<text x="319" y="112" class="t2" text-anchor="middle">commitments, zero-knowledge proofs for NP</text>
<rect class="box" x="500" y="92" width="200" height="30" rx="5"/>
<text x="600" y="112" class="t2" text-anchor="middle">signatures (hash-based)</text>
<path class="edge" d="M79 76V107H176" marker-end="url(#cr-map)"/>
<path class="edge" d="M79 107V134H600V126" marker-end="url(#cr-map)"/>
<text x="20" y="172" class="th">From a problem with more structure</text>
<rect class="w2" x="20" y="186" width="218" height="30" rx="5"/>
<text x="129" y="206" class="t2" text-anchor="middle">factoring</text>
<path class="edge" d="M238 201H276" marker-end="url(#cr-map)"/>
<rect class="box" x="280" y="186" width="228" height="30" rx="5"/>
<text x="394" y="206" class="t2" text-anchor="middle">RSA-OAEP, RSA-PSS</text>
<text x="524" y="206" class="t2">broken by Shor’s algorithm</text>
<rect class="w2" x="20" y="226" width="218" height="30" rx="5"/>
<text x="129" y="246" class="t2" text-anchor="middle">discrete logarithm</text>
<path class="edge" d="M238 241H276" marker-end="url(#cr-map)"/>
<rect class="box" x="280" y="226" width="228" height="30" rx="5"/>
<text x="394" y="246" class="t2" text-anchor="middle">Diffie–Hellman, ECDSA, EdDSA</text>
<text x="524" y="246" class="t2">broken by Shor’s algorithm</text>
<rect class="w1" x="20" y="266" width="218" height="30" rx="5"/>
<text x="129" y="286" class="t2" text-anchor="middle">noisy linear algebra on lattices</text>
<path class="edge" d="M238 281H276" marker-end="url(#cr-map)"/>
<rect class="box" x="280" y="266" width="228" height="30" rx="5"/>
<text x="394" y="286" class="t2" text-anchor="middle">ML-KEM, ML-DSA, FN-DSA</text>
<text x="524" y="286" class="t2">no efficient attack known</text>
<rect class="w1" x="20" y="306" width="218" height="30" rx="5"/>
<text x="129" y="326" class="t2" text-anchor="middle">decoding random codes</text>
<path class="edge" d="M238 321H276" marker-end="url(#cr-map)"/>
<rect class="box" x="280" y="306" width="228" height="30" rx="5"/>
<text x="394" y="326" class="t2" text-anchor="middle">HQC, Classic McEliece</text>
<text x="524" y="326" class="t2">no efficient attack known</text>
</svg>
<figcaption>Which assumption supports which scheme. Everything in the upper half follows from the weakest assumption in cryptography. The lower half needs structured problems, and Shor's algorithm solves the two on which nearly all public-key cryptography was built until 2024.</figcaption>
</figure>

## Provable security and reductions

Before the 1980s, ciphers were designed, broken and patched, and nobody had said precisely what "secure" meant. The approach begun by Goldwasser and Micali replaced this with three ingredients: a **formal definition** (usually a game between a challenger and an adversary), a **precise assumption**, and a **proof by reduction** from the assumption to the definition.

### Asymptotic and concrete security

Everything is parameterized by a **security parameter** $n$. "Efficient" means **probabilistic polynomial time (PPT)** in $n$; "negligible" means eventually smaller than every inverse polynomial.

**Definition (negligible function).** A function $\mu : \mathbb{N} \to \mathbb{R}_{\ge 0}$ is **negligible** if for every polynomial $p$ there is an $N$ such that for all $n > N$,

$$\mu(n) < \frac{1}{p(n)}.$$

Equivalently $\mu(n) = n^{-\omega(1)}$. Both $2^{-n}$ and $n^{-\log n}$ are negligible; $n^{-100}$ is not.

A scheme is secure if every PPT adversary has negligible **advantage** in its security game. Negligible functions are closed under addition and under multiplication by polynomials, which is exactly what lets polynomially many proof steps be chained together.

Practitioners use the **concrete** version: a scheme is $(t, \varepsilon)$-secure if no adversary running in time at most $t$ has advantage greater than $\varepsilon$. A "128-bit secure" scheme is one for which $t/\varepsilon \gtrsim 2^{128}$ for every known attack. Concrete statements make the cost of a reduction visible, which the asymptotic view hides.

### What a reduction is

To prove "scheme $S$ is secure if problem $P$ is hard":

1. Suppose a PPT adversary $\mathcal{A}$ breaks $S$ with non-negligible advantage $\varepsilon(n)$.
2. Build a PPT algorithm $R^{\mathcal{A}}$ that, given an instance of $P$, **simulates** the security game for $\mathcal{A}$ with the instance embedded in it, and uses $\mathcal{A}$'s output to solve the instance.
3. Show $R^{\mathcal{A}}$ succeeds with non-negligible probability, contradicting the hardness of $P$.

The quality of a reduction is its **tightness**. If $\mathcal{A}$ runs in time $t$ with advantage $\varepsilon$ and $R^{\mathcal{A}}$ runs in time $t' \approx t$ with advantage $\varepsilon' \approx \varepsilon$, the reduction is tight. If instead $\varepsilon' \approx \varepsilon^2/q$ (typical of forking-lemma proofs, with $q$ the number of hash queries), the guarantee degrades and parameters must be enlarged to compensate. In practice the looseness is often ignored.

### The hybrid argument

To prove two distributions indistinguishable, walk between them through a sequence of **hybrids**, each differing from the next in one small, separately justified step.

**Lemma (hybrid argument).** If a distinguisher tells $D_0$ from $D_k$ with advantage $\varepsilon$, it tells some adjacent pair $D_i, D_{i+1}$ apart with advantage at least $\varepsilon/k$.

**Proof.** Let $p_i = \Pr[\text{distinguisher outputs } 1 \text{ on } D_i]$. Then

$$\varepsilon = |p_0 - p_k| = \left| \sum_{i=0}^{k-1} (p_i - p_{i+1}) \right| \le \sum_{i=0}^{k-1} |p_i - p_{i+1}|,$$

so some term is at least $\varepsilon/k$. With $k$ polynomial and each adjacent pair indistinguishable, $\varepsilon$ is negligible. $\square$

Modern proofs are usually written as a **sequence of games** (Shoup; Bellare–Rogaway): Game 0 is the real security experiment, each subsequent game changes one thing, and the final game is one in which the adversary provably has advantage zero. The total advantage is bounded by the sum of the per-step differences.

## One-way functions

The one-way function (OWF) is the **minimal** assumption of complexity-based cryptography: almost every cryptographic primitive implies a OWF, and OWFs in turn imply PRGs, PRFs, MACs, commitments, private-key encryption, and signatures (Rompel, 1990). Whether OWFs exist is open; their existence implies $\mathrm{P} \ne \mathrm{NP}$, though the converse is not known.

**Definition (one-way function).** A function $f : \{0,1\}^{*} \to \{0,1\}^{*}$ is **one-way** if it is computable in polynomial time and for every PPT adversary $\mathcal{A}$,

$$\Pr_{x \leftarrow \{0,1\}^{n}}\left[\, f\left(\mathcal{A}(1^{n}, f(x))\right) = f(x) \,\right] \le \mathrm{negl}(n).$$

The adversary only has to find *some* preimage, not $x$ itself. It receives $1^n$ so that its running time is measured against the input length $n$ even when $f$ shrinks its input.

### Hardcore predicates and Goldreich–Levin

A OWF may leak a lot about $x$ (for example, half its bits). Pseudorandomness needs a **hardcore predicate**: one bit of $x$ that is as hard to guess from $f(x)$ as inverting $f$.

**Goldreich–Levin theorem (1989).** For any one-way $f$, define $g(x, r) = (f(x), r)$ with $|r| = |x|$. Then

$$\mathrm{hc}(x, r) = \langle x, r \rangle = \bigoplus_{i} x_i r_i$$

is a hardcore predicate for $g$: no PPT adversary predicts it from $(f(x), r)$ with probability non-negligibly better than $1/2$.

The proof is a list-decoding argument for the Hadamard code: a predictor for $\langle x, r \rangle$ that beats $1/2$ by $\varepsilon$ is converted into an inverter that recovers $x$ with probability polynomial in $\varepsilon$. This step takes us from "hard to invert" to "looks random".

### Candidate one-way functions

| Candidate | Forward direction | Inverting it means solving |
|---|---|---|
| Multiplication | $(p, q) \mapsto pq$ for random primes | Integer factoring |
| Modular exponentiation | $x \mapsto g^x \bmod p$ | Discrete logarithm |
| Rabin | $x \mapsto x^2 \bmod N$ | Factoring $N$ (equivalent) |
| Subset sum | $S \mapsto \sum_{i \in S} a_i \bmod 2^n$ | Random subset sum |
| Ajtai | $\mathbf{x} \mapsto A\mathbf{x} \bmod q$ for short $\mathbf{x}$ | Short Integer Solution (SIS) |
| Block cipher / hash | $k \mapsto \mathrm{AES}_k(0)$, $x \mapsto H(x)$ | Heuristic: no reduction, decades of cryptanalysis |

## Computational hardness assumptions

Public-key cryptography needs structured hardness: a trapdoor (RSA), a homomorphism (Diffie–Hellman), or noisy linear algebra (LWE). Each assumption has a best known classical attack, and those attacks set key sizes.

### Factoring and RSA

**Factoring assumption.** For $N = pq$ with $p, q$ random $n/2$-bit primes, no PPT algorithm outputs $\{p, q\}$ from $N$ with non-negligible probability.

**RSA assumption.** Given $(N, e)$ with $\gcd(e, \varphi(N)) = 1$ and uniform $y \in \mathbb{Z}_N^{*}$, no PPT algorithm finds $x$ with $x^e \equiv y \pmod N$ with non-negligible probability.

The trapdoor is $d = e^{-1} \bmod \varphi(N)$, computable from $\varphi(N) = (p-1)(q-1)$. Factoring $N$ breaks RSA, but the converse is not known: breaking RSA might be easier than factoring. The best classical attack is the **General Number Field Sieve**, with heuristic running time

$$L_N\left[\tfrac{1}{3}, c\right] = \exp\left( (c + o(1)) (\ln N)^{1/3} (\ln \ln N)^{2/3} \right), \qquad c = \left(\tfrac{64}{9}\right)^{1/3} \approx 1.923.$$

This curve is sub-exponential, so doubling the modulus length buys far less than doubling the security level. NIST rates 2048-bit RSA at 112 bits and 3072-bit at 128 bits.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 350" role="img" aria-label="Security level against key size: symmetric keys give k bits, elliptic curves half of k, and RSA grows much more slowly">
<path class="grid" d="M60 30V300"/>
<text x="60" y="318" class="t2" text-anchor="middle">128</text>
<path class="grid" d="M148.6 30V300"/>
<text x="148.6" y="318" class="t2" text-anchor="middle">256</text>
<path class="grid" d="M237.1 30V300"/>
<text x="237.1" y="318" class="t2" text-anchor="middle">512</text>
<path class="grid" d="M325.7 30V300"/>
<text x="325.7" y="318" class="t2" text-anchor="middle">1,024</text>
<path class="grid" d="M414.3 30V300"/>
<text x="414.3" y="318" class="t2" text-anchor="middle">2,048</text>
<path class="grid" d="M502.9 30V300"/>
<text x="502.9" y="318" class="t2" text-anchor="middle">4,096</text>
<path class="grid" d="M591.4 30V300"/>
<text x="591.4" y="318" class="t2" text-anchor="middle">8,192</text>
<path class="grid" d="M680 30V300"/>
<text x="680" y="318" class="t2" text-anchor="middle">16,384</text>
<path class="grid" d="M60 255H680"/>
<text x="52" y="259" class="t2" text-anchor="end">80</text>
<path class="grid" d="M60 201H680"/>
<text x="52" y="205" class="t2" text-anchor="end">128</text>
<path class="grid" d="M60 129H680"/>
<text x="52" y="133" class="t2" text-anchor="end">192</text>
<path class="grid" d="M60 57H680"/>
<text x="52" y="61" class="t2" text-anchor="end">256</text>
<path class="axis" d="M60 300H680"/>
<text x="370" y="338" class="t2" text-anchor="middle">key size in bits (log scale)</text>
<text x="60" y="18" class="t2">security level in bits</text>
<path class="edge dash" d="M60 201H466.1"/>
<path class="s1" d="M60 201L64.4 195.9L68.9 190.7L73.3 185.2L77.7 179.6L82.1 173.8L86.6 167.7L91 161.5L95.4 155L99.9 148.3L104.3 141.4L108.7 134.2L113.1 126.7L117.6 119L122 111.1L126.4 102.8L130.9 94.3L135.3 85.4L139.7 76.3L144.1 66.8L148.6 57"/>
<path class="s2" d="M60 273L64.4 270.5L68.9 267.8L73.3 265.1L77.7 262.3L82.1 259.4L86.6 256.4L91 253.2L95.4 250L99.9 246.6L104.3 243.2L108.7 239.6L113.1 235.9L117.6 232L122 228L126.4 223.9L130.9 219.6L135.3 215.2L139.7 210.6L144.1 205.9L148.6 201L153 195.9L157.4 190.7L161.9 185.2L166.3 179.6L170.7 173.8L175.1 167.7L179.6 161.5L184 155L188.4 148.3L192.9 141.4L197.3 134.2L201.7 126.7L206.1 119L210.6 111.1L215 102.8L219.4 94.3L223.9 85.4L228.3 76.3L232.7 66.8L237.1 57"/>
<path class="s3" d="M237.1 280.7L246 278.4L254.9 276.1L263.7 273.7L272.6 271.3L281.4 268.7L290.3 266.1L299.1 263.5L308 260.7L316.9 257.9L325.7 255L334.6 252L343.4 248.9L352.3 245.8L361.1 242.6L370 239.2L378.9 235.8L387.7 232.3L396.6 228.7L405.4 224.9L414.3 221.1L423.1 217.2L432 213.2L440.9 209L449.7 204.7L458.6 200.4L467.4 195.8L476.3 191.2L485.1 186.5L494 181.6L502.9 176.6L511.7 171.4L520.6 166.1L529.4 160.6L538.3 155L547.1 149.3L556 143.4L564.9 137.3L573.7 131.1L582.6 124.7L591.4 118.1L600.3 111.3L609.1 104.4L618 97.2L626.9 89.9L635.7 82.4L644.6 74.6L653.4 66.7L662.3 58.5L671.1 50.1L680 41.5"/>
<circle class="f1" cx="60" cy="201" r="4.5"/>
<circle class="f1" cx="148.6" cy="57" r="4.5"/>
<circle class="f2" cx="148.6" cy="201" r="4.5"/>
<circle class="f2" cx="200.4" cy="129" r="4.5"/>
<circle class="f2" cx="237.1" cy="57" r="4.5"/>
<circle class="f3" cx="414.3" cy="221.1" r="4.5"/>
<circle class="f3" cx="466.1" cy="196.5" r="4.5"/>
<circle class="f3" cx="583.2" cy="124.2" r="4.5"/>
<circle class="f3" cx="671.8" cy="49.6" r="4.5"/>
<text x="72" y="223" class="t2">AES-128</text>
<text x="138.6" y="49" class="t2" text-anchor="end">AES-256</text>
<text x="158.6" y="221" class="t2">P-256, X25519</text>
<text x="211.4" y="134" class="t2">P-384</text>
<text x="247.1" y="62" class="t2">512-bit curves</text>
<text x="423.3" y="241.1" class="t2">RSA-2048</text>
<text x="476.1" y="214.5" class="t2">RSA-3072</text>
<text x="659.8" y="51.6" class="t2" text-anchor="end">RSA-15360</text>
</svg>
<figcaption>Key length needed for a given attack cost. Symmetric keys follow the top line, elliptic curves need twice the length because of square-root attacks, and RSA pays for the sub-exponential number field sieve. The RSA curve is the estimate in NIST's FIPS 140 implementation guidance, which is the formula above minus a small calibration constant. Along the dashed line, 128-bit security costs 128, 256 and about 3,000 bits.</figcaption>
</figure>

### The discrete-logarithm family

Let $\mathbb{G} = \langle g \rangle$ be cyclic of prime order $q$, such as a subgroup of $\mathbb{Z}_p^{*}$ or an elliptic-curve group.

**Discrete log (DL).** Given $h = g^x$ for uniform $x \in \mathbb{Z}_q$, find $x$.

**Computational Diffie–Hellman (CDH).** Given $(g^a, g^b)$, compute $g^{ab}$.

**Decisional Diffie–Hellman (DDH).** Distinguish $(g^a, g^b, g^{ab})$ from $(g^a, g^b, g^c)$ for uniform $c$.

Solving DL solves CDH, and solving CDH solves DDH, so the assumptions strengthen in the order DL, CDH, DDH. DDH is false in some groups where DL is believed hard (e.g. groups with an efficient pairing), which is why the choice of group matters. In $\mathbb{Z}_p^{*}$ a relative of the number field sieve applies, so $p$ must be as long as an RSA modulus.

### Elliptic curves

An elliptic curve gives a group in which no attack better than the generic $O(\sqrt{q})$ algorithms (Pollard's rho, baby-step giant-step) is known, provided the curve is well chosen. A 256-bit curve therefore gives about 128-bit security.

The group consists of the solutions of $y^2 = x^3 + ax + b$ together with a point at infinity $\mathcal{O}$, which acts as zero. A line meets a cubic in three points, and the group law says that three points on a line sum to $\mathcal{O}$. So to add $P$ and $Q$, find the third intersection and reflect it in the $x$-axis:

$$\lambda = \frac{y_2 - y_1}{x_2 - x_1} \ \ (P \ne \pm Q), \qquad \lambda = \frac{3x_1^2 + a}{2y_1} \ \ (P = Q,\ y_1 \ne 0),$$

$$x_3 = \lambda^2 - x_1 - x_2, \qquad y_3 = \lambda(x_1 - x_3) - y_1.$$

These formulas use only field operations. They therefore make sense over $\mathbb{F}_p$, where division means multiplying by a modular inverse and no picture of a smooth curve remains. Associativity, the one group axiom that is not obvious, survives because it is an algebraic identity.

{% include lab.html id="elliptic-curve" title="Adding points on an elliptic curve" caption="Drag P and Q. On the left the chord meets the curve once more and the reflection of that point is the sum. On the right the same formulas run modulo p: the ringed points are the solutions of the line equation, exactly three of them on the curve when counted with multiplicity. Then switch to multiples of P and step k. Nothing on the right hints at how many steps were taken, and that is the discrete logarithm problem." %}

For example, take $y^2 = x^3 - 3x + 3$ over $\mathbb{F}_{17}$. The points number 22, plus $\mathcal{O}$, so the group has order 23. Since 23 is prime, every point except $\mathcal{O}$ generates it. Adding $P = (1, 1)$ to itself gives $\lambda = (3 - 3)/2 = 0$, so $2P = (0 - 2,\ 0 - 1) = (15, 16)$. Check: $16^2 = 256 \equiv 1$ and $15^3 - 3 \cdot 15 + 3 = 3333 \equiv 1 \pmod{17}$.

Computing $kP$ takes about $\log_2 k$ doublings and at most as many additions, while recovering $k$ takes about $\sqrt{q}$ steps. For a 256-bit curve that is at most 512 operations against about $2^{128}$. "Well chosen" excludes known weak families: curves with exactly $p$ points, on which discrete logarithms are easy, and curves with a small embedding degree, whose logarithms transfer into a finite field. The formulas in software, and the standard curves, are covered in [Applied Cryptography](../../technology/cybersecurity/cryptography.html#elliptic-curves).

### Lattices: LWE and SIS

A **lattice** $\Lambda = \{ \sum_i z_i \mathbf{b}_i : z_i \in \mathbb{Z} \}$ is the set of integer combinations of linearly independent basis vectors $\mathbf{b}_i \in \mathbb{R}^m$. The same lattice has many bases, and they are not equally useful.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 315" role="img" aria-label="Two bases of the same lattice. Rounding a target point in the short basis finds the nearest lattice point; rounding in the long basis lands elsewhere">
<defs><marker id="cr-lat" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker><clipPath id="cr-c1"><path d="M20 35H325V280H20z"/></clipPath><clipPath id="cr-c0"><path d="M385 35H695V280H385z"/></clipPath></defs>
<text x="20" y="22" class="th">Short basis: rounding works</text>
<circle class="head" cx="32" cy="260" r="2.6"/>
<circle class="head" cx="23" cy="229" r="2.6"/>
<circle class="head" cx="68" cy="253" r="2.6"/>
<circle class="head" cx="59" cy="222" r="2.6"/>
<circle class="head" cx="50" cy="191" r="2.6"/>
<circle class="head" cx="41" cy="160" r="2.6"/>
<circle class="head" cx="32" cy="129" r="2.6"/>
<circle class="head" cx="23" cy="98" r="2.6"/>
<circle class="head" cx="104" cy="246" r="2.6"/>
<circle class="head" cx="95" cy="215" r="2.6"/>
<circle class="head" cx="86" cy="184" r="2.6"/>
<circle class="head" cx="77" cy="153" r="2.6"/>
<circle class="head" cx="68" cy="122" r="2.6"/>
<circle class="head" cx="59" cy="91" r="2.6"/>
<circle class="head" cx="50" cy="60" r="2.6"/>
<circle class="head" cx="149" cy="270" r="2.6"/>
<circle class="head" cx="140" cy="239" r="2.6"/>
<circle class="head" cx="131" cy="208" r="2.6"/>
<circle class="head" cx="122" cy="177" r="2.6"/>
<circle class="head" cx="113" cy="146" r="2.6"/>
<circle class="head" cx="104" cy="115" r="2.6"/>
<circle class="head" cx="95" cy="84" r="2.6"/>
<circle class="head" cx="86" cy="53" r="2.6"/>
<circle class="head" cx="185" cy="263" r="2.6"/>
<circle class="head" cx="176" cy="232" r="2.6"/>
<circle class="head" cx="167" cy="201" r="2.6"/>
<circle class="head" cx="158" cy="170" r="2.6"/>
<circle class="head" cx="149" cy="139" r="2.6"/>
<circle class="head" cx="140" cy="108" r="2.6"/>
<circle class="head" cx="131" cy="77" r="2.6"/>
<circle class="head" cx="122" cy="46" r="2.6"/>
<circle class="head" cx="221" cy="256" r="2.6"/>
<circle class="head" cx="212" cy="225" r="2.6"/>
<circle class="head" cx="203" cy="194" r="2.6"/>
<circle class="head" cx="194" cy="163" r="2.6"/>
<circle class="head" cx="185" cy="132" r="2.6"/>
<circle class="head" cx="176" cy="101" r="2.6"/>
<circle class="head" cx="167" cy="70" r="2.6"/>
<circle class="head" cx="257" cy="249" r="2.6"/>
<circle class="head" cx="248" cy="218" r="2.6"/>
<circle class="head" cx="239" cy="187" r="2.6"/>
<circle class="head" cx="230" cy="156" r="2.6"/>
<circle class="head" cx="221" cy="125" r="2.6"/>
<circle class="head" cx="212" cy="94" r="2.6"/>
<circle class="head" cx="203" cy="63" r="2.6"/>
<circle class="head" cx="302" cy="273" r="2.6"/>
<circle class="head" cx="293" cy="242" r="2.6"/>
<circle class="head" cx="284" cy="211" r="2.6"/>
<circle class="head" cx="275" cy="180" r="2.6"/>
<circle class="head" cx="266" cy="149" r="2.6"/>
<circle class="head" cx="257" cy="118" r="2.6"/>
<circle class="head" cx="248" cy="87" r="2.6"/>
<circle class="head" cx="239" cy="56" r="2.6"/>
<circle class="head" cx="311" cy="173" r="2.6"/>
<circle class="head" cx="302" cy="142" r="2.6"/>
<circle class="head" cx="293" cy="111" r="2.6"/>
<circle class="head" cx="284" cy="80" r="2.6"/>
<circle class="head" cx="275" cy="49" r="2.6"/>
<circle class="head" cx="311" cy="42" r="2.6"/>
<path class="w1" d="M117.5 227L153.5 220L144.5 189L108.5 196Z" fill-opacity="0.6" clip-path="url(#cr-c1)"/>
<path class="edge" d="M95 215L131 208" marker-end="url(#cr-lat)"/>
<text x="145" y="226" class="th">b₁</text>
<path class="edge" d="M95 215L86 184" marker-end="url(#cr-lat)"/>
<text x="68" y="176" class="th">b₂</text>
<circle class="f2" cx="119.1" cy="203.8" r="5.5"/>
<circle class="f1" cx="131" cy="208" r="6"/>
<path class="edge dash" d="M119.1 203.8L131 208"/>
<text x="390" y="22" class="th">Long basis, same lattice: rounding fails</text>
<circle class="head" cx="402" cy="260" r="2.6"/>
<circle class="head" cx="393" cy="229" r="2.6"/>
<circle class="head" cx="438" cy="253" r="2.6"/>
<circle class="head" cx="429" cy="222" r="2.6"/>
<circle class="head" cx="420" cy="191" r="2.6"/>
<circle class="head" cx="411" cy="160" r="2.6"/>
<circle class="head" cx="402" cy="129" r="2.6"/>
<circle class="head" cx="393" cy="98" r="2.6"/>
<circle class="head" cx="474" cy="246" r="2.6"/>
<circle class="head" cx="465" cy="215" r="2.6"/>
<circle class="head" cx="456" cy="184" r="2.6"/>
<circle class="head" cx="447" cy="153" r="2.6"/>
<circle class="head" cx="438" cy="122" r="2.6"/>
<circle class="head" cx="429" cy="91" r="2.6"/>
<circle class="head" cx="420" cy="60" r="2.6"/>
<circle class="head" cx="519" cy="270" r="2.6"/>
<circle class="head" cx="510" cy="239" r="2.6"/>
<circle class="head" cx="501" cy="208" r="2.6"/>
<circle class="head" cx="492" cy="177" r="2.6"/>
<circle class="head" cx="483" cy="146" r="2.6"/>
<circle class="head" cx="474" cy="115" r="2.6"/>
<circle class="head" cx="465" cy="84" r="2.6"/>
<circle class="head" cx="456" cy="53" r="2.6"/>
<circle class="head" cx="555" cy="263" r="2.6"/>
<circle class="head" cx="546" cy="232" r="2.6"/>
<circle class="head" cx="537" cy="201" r="2.6"/>
<circle class="head" cx="528" cy="170" r="2.6"/>
<circle class="head" cx="519" cy="139" r="2.6"/>
<circle class="head" cx="510" cy="108" r="2.6"/>
<circle class="head" cx="501" cy="77" r="2.6"/>
<circle class="head" cx="492" cy="46" r="2.6"/>
<circle class="head" cx="591" cy="256" r="2.6"/>
<circle class="head" cx="582" cy="225" r="2.6"/>
<circle class="head" cx="573" cy="194" r="2.6"/>
<circle class="head" cx="564" cy="163" r="2.6"/>
<circle class="head" cx="555" cy="132" r="2.6"/>
<circle class="head" cx="546" cy="101" r="2.6"/>
<circle class="head" cx="537" cy="70" r="2.6"/>
<circle class="head" cx="627" cy="249" r="2.6"/>
<circle class="head" cx="618" cy="218" r="2.6"/>
<circle class="head" cx="609" cy="187" r="2.6"/>
<circle class="head" cx="600" cy="156" r="2.6"/>
<circle class="head" cx="591" cy="125" r="2.6"/>
<circle class="head" cx="582" cy="94" r="2.6"/>
<circle class="head" cx="573" cy="63" r="2.6"/>
<circle class="head" cx="672" cy="273" r="2.6"/>
<circle class="head" cx="663" cy="242" r="2.6"/>
<circle class="head" cx="654" cy="211" r="2.6"/>
<circle class="head" cx="645" cy="180" r="2.6"/>
<circle class="head" cx="636" cy="149" r="2.6"/>
<circle class="head" cx="627" cy="118" r="2.6"/>
<circle class="head" cx="618" cy="87" r="2.6"/>
<circle class="head" cx="609" cy="56" r="2.6"/>
<circle class="head" cx="681" cy="173" r="2.6"/>
<circle class="head" cx="672" cy="142" r="2.6"/>
<circle class="head" cx="663" cy="111" r="2.6"/>
<circle class="head" cx="654" cy="80" r="2.6"/>
<circle class="head" cx="645" cy="49" r="2.6"/>
<circle class="head" cx="681" cy="42" r="2.6"/>
<path class="w3" d="M334.5 355L424.5 272L541.5 151L451.5 234Z" fill-opacity="0.6" clip-path="url(#cr-c0)"/>
<path class="edge" d="M465 215L555 132" marker-end="url(#cr-lat)"/>
<text x="569" y="142" class="th">b₁</text>
<path class="edge" d="M465 215L582 94" marker-end="url(#cr-lat)"/>
<text x="586" y="86" class="th">b₂</text>
<circle class="f2" cx="489.1" cy="203.8" r="5.5"/>
<circle class="f3" cx="438" cy="253" r="6"/>
<path class="edge dash" d="M489.1 203.8L438 253"/>
<circle class="f2" cx="30" cy="298" r="5.5"/>
<text x="42" y="303" class="t2">target</text>
<circle class="f1" cx="110" cy="298" r="6"/>
<text x="122" y="303" class="t2">answer from the short basis: the nearest point</text>
<circle class="f3" cx="400" cy="298" r="6"/>
<text x="412" y="303" class="t2">answer from the long basis: a distant point</text>
</svg>
<figcaption>Both bases generate exactly the same points. To find the lattice point near a target, write the target in the basis and round the coefficients; the tinted cell is the region that rounds to the chosen point. A short basis has compact cells and gives the right answer. A long, skewed basis has thin cells and gives a wrong one. In high dimension, the short basis is the secret key, and computing one from the long basis is the hard problem.</figcaption>
</figure>

The underlying hard problems are approximate versions of the **Shortest Vector Problem** (GapSVP) and the **Shortest Independent Vectors Problem** (SIVP). Lattices lead post-quantum cryptography because the best known quantum algorithms for them are still exponential, only slightly faster than the classical ones, and because they admit worst-case to average-case reductions.

**Learning With Errors (Regev, 2005).** Fix dimension $n$, modulus $q$, and a narrow error distribution $\chi$ over $\mathbb{Z}$ (e.g. a discrete Gaussian of width $\alpha q$). For a secret $\mathbf{s} \in \mathbb{Z}_q^{n}$, an LWE sample is

$$(\mathbf{a},\ b) = \left(\mathbf{a},\ \langle \mathbf{a}, \mathbf{s} \rangle + e \bmod q\right), \qquad \mathbf{a} \leftarrow \mathbb{Z}_q^{n},\ e \leftarrow \chi.$$

- **Search-LWE:** recover $\mathbf{s}$ from polynomially many samples.
- **Decision-LWE:** distinguish $(A,\ A\mathbf{s} + \mathbf{e})$ from $(A,\ \mathbf{u})$ with $\mathbf{u}$ uniform in $\mathbb{Z}_q^{m}$.

Without $\mathbf{e}$, Gaussian elimination recovers $\mathbf{s}$ immediately. Elimination adds many equations together, and with noise present the errors add up until they swamp the signal. A legitimate receiver avoids this by never eliminating anything, as in Regev's encryption of a single bit:

```python
import numpy as np

rng = np.random.default_rng(1)
n, q, m = 8, 257, 40                       # toy sizes: insecure, but the noise bound is real

s = rng.integers(0, q, n)                  # secret key
A = rng.integers(0, q, (m, n))
e = rng.integers(-1, 2, m)                 # small errors in {-1, 0, 1}
b = (A @ s + e) % q                        # public key: (A, b)

def encrypt(bit):
    r = rng.integers(0, 2, m)              # random subset of the m samples
    return (r @ A) % q, (r @ b + bit * (q // 2)) % q

def decrypt(u, v):
    d = int(v - u @ s) % q                 # = bit * 128 + (r . e), with |r . e| <= 40 < q/4
    return int(q // 4 < d < 3 * q // 4)

bits = [1, 0, 1, 1, 0, 0, 1, 0]
assert [decrypt(*encrypt(x)) for x in bits] == bits
```

The bit is encoded as 0 or $q/2$, the two values farthest apart modulo $q$. Decryption cancels $\mathbf{r}^{T}A\mathbf{s}$ and leaves the bit plus a sum of at most 40 small errors, which rounding removes. ML-KEM is this idea with polynomials in place of numbers, tuned sizes, and protection against chosen ciphertexts.

**Regev's worst-case to average-case reduction.** If some efficient algorithm solves decision-LWE for random instances, then there is an efficient **quantum** algorithm for GapSVP and SIVP on **every** $n$-dimensional lattice within approximation factor $\tilde{O}(n/\alpha)$. Peikert (2009) and Brakerski–Langlois–Peikert–Regev–Stehlé (2013) made the reduction classical for GapSVP.

The dual problem **SIS** (find a short nonzero $\mathbf{z}$ with $A\mathbf{z} \equiv \mathbf{0} \pmod q$) is also worst-case hard (Ajtai, 1996) and underlies lattice signatures. Deployed schemes use **Module-LWE / Module-SIS**, where $A$ is a small matrix over the polynomial ring $\mathbb{Z}_q[X]/(X^{256} + 1)$. The structure shrinks keys by roughly a factor of the ring degree; its reductions are to worst-case problems on module lattices, a narrower class whose hardness is well studied but younger.

### Security levels

NIST SP 800-57 relates classical key sizes by estimated attack cost. The PQC standards define matching **categories**: category 1 is as hard to break as AES-128 key search, category 3 as AES-192, category 5 as AES-256.

| Security (bits) | Symmetric key | Hash output (collisions) | RSA / finite-field DH | Elliptic curve | PQC category |
|---|---|---|---|---|---|
| 112 | 3-key 3DES (retired) | 224 | 2048 | 224 | — |
| 128 | AES-128 | 256 | 3072 | 256 | 1 |
| 192 | AES-192 | 384 | 7680 | 384 | 3 |
| 256 | AES-256 | 512 | 15360 | 512 | 5 |

## PRGs, PRFs, and symmetric encryption

### Pseudorandom generators

**Definition (PRG).** A deterministic polynomial-time $G : \{0,1\}^{n} \to \{0,1\}^{\ell(n)}$ with $\ell(n) > n$ is a **pseudorandom generator** if for every PPT distinguisher $D$,

$$\left| \Pr_{s \leftarrow \{0,1\}^{n}}[D(G(s)) = 1] - \Pr_{u \leftarrow \{0,1\}^{\ell(n)}}[D(u) = 1] \right| \le \mathrm{negl}(n).$$

Håstad, Impagliazzo, Levin, and Luby (HILL, 1999) proved that any OWF yields a PRG. The special case of a one-way *permutation* $f$ with hardcore bit $\mathrm{hc}$ is short: $s \mapsto (f(s), \mathrm{hc}(s))$ stretches by one bit, and iterating gives the Blum–Micali generator

$$G(s) = \left(\mathrm{hc}(s),\ \mathrm{hc}(f(s)),\ \mathrm{hc}(f^2(s)),\ \dots,\ \mathrm{hc}(f^{\ell-1}(s))\right).$$

### Pseudorandom functions and permutations

**Definition (PRF).** A keyed function $F : \{0,1\}^{n} \times \{0,1\}^{n} \to \{0,1\}^{n}$ is a **pseudorandom function** if no PPT distinguisher with oracle access can tell $F_k$ (uniform $k$) from a uniformly random function $R$:

$$\left| \Pr_{k}[D^{F_k(\cdot)} = 1] - \Pr_{R}[D^{R(\cdot)} = 1] \right| \le \mathrm{negl}(n).$$

The **GGM construction** (Goldreich–Goldwasser–Micali, 1986) builds a PRF from a length-doubling PRG $G(s) = (G_0(s), G_1(s))$ by walking a binary tree: on input $x = x_1 \cdots x_n$,

$$F_k(x) = G_{x_n}\left( \cdots G_{x_2}(G_{x_1}(k)) \cdots \right).$$

<figure class="fig fig--wide">
<svg viewBox="0 0 740 285" role="img" aria-label="Binary tree of depth three. The input 101 selects the path right, left, right from the key k to one leaf">
<path class="edge" d="M372 60L196 102"/>
<text x="276" y="72" class="t2" text-anchor="middle">G₀</text>
<path class="sa" d="M372 60L548 102"/>
<text x="468" y="72" class="t2" text-anchor="middle">G₁</text>
<path class="edge" d="M196 132L108 174"/>
<text x="140" y="148" class="t2" text-anchor="middle">G₀</text>
<path class="edge" d="M196 132L284 174"/>
<text x="252" y="148" class="t2" text-anchor="middle">G₁</text>
<path class="sa" d="M548 132L460 174"/>
<text x="492" y="148" class="t2" text-anchor="middle">G₀</text>
<path class="edge" d="M548 132L636 174"/>
<text x="604" y="148" class="t2" text-anchor="middle">G₁</text>
<path class="edge" d="M108 204L64 246"/>
<text x="70" y="225" class="t2" text-anchor="middle">G₀</text>
<path class="edge" d="M108 204L152 246"/>
<text x="146" y="225" class="t2" text-anchor="middle">G₁</text>
<path class="edge" d="M284 204L240 246"/>
<text x="246" y="225" class="t2" text-anchor="middle">G₀</text>
<path class="edge" d="M284 204L328 246"/>
<text x="322" y="225" class="t2" text-anchor="middle">G₁</text>
<path class="edge" d="M460 204L416 246"/>
<text x="422" y="225" class="t2" text-anchor="middle">G₀</text>
<path class="sa" d="M460 204L504 246"/>
<text x="498" y="225" class="t2" text-anchor="middle">G₁</text>
<path class="edge" d="M636 204L592 246"/>
<text x="598" y="225" class="t2" text-anchor="middle">G₀</text>
<path class="edge" d="M636 204L680 246"/>
<text x="674" y="225" class="t2" text-anchor="middle">G₁</text>
<rect class="hot" x="340" y="30" width="64" height="30" rx="5"/>
<text x="372" y="50" class="th" text-anchor="middle">k</text>
<rect class="box" x="164" y="102" width="64" height="30" rx="5"/>
<text x="196" y="122" class="th" text-anchor="middle">k₀</text>
<rect class="hot" x="516" y="102" width="64" height="30" rx="5"/>
<text x="548" y="122" class="th" text-anchor="middle">k₁</text>
<rect class="box" x="76" y="174" width="64" height="30" rx="5"/>
<text x="108" y="194" class="th" text-anchor="middle">k₀₀</text>
<rect class="box" x="252" y="174" width="64" height="30" rx="5"/>
<text x="284" y="194" class="th" text-anchor="middle">k₀₁</text>
<rect class="hot" x="428" y="174" width="64" height="30" rx="5"/>
<text x="460" y="194" class="th" text-anchor="middle">k₁₀</text>
<rect class="box" x="604" y="174" width="64" height="30" rx="5"/>
<text x="636" y="194" class="th" text-anchor="middle">k₁₁</text>
<rect class="box" x="32" y="246" width="64" height="30" rx="5"/>
<text x="64" y="266" class="t2" text-anchor="middle">F(k, 000)</text>
<rect class="box" x="120" y="246" width="64" height="30" rx="5"/>
<text x="152" y="266" class="t2" text-anchor="middle">F(k, 001)</text>
<rect class="box" x="208" y="246" width="64" height="30" rx="5"/>
<text x="240" y="266" class="t2" text-anchor="middle">F(k, 010)</text>
<rect class="box" x="296" y="246" width="64" height="30" rx="5"/>
<text x="328" y="266" class="t2" text-anchor="middle">F(k, 011)</text>
<rect class="box" x="384" y="246" width="64" height="30" rx="5"/>
<text x="416" y="266" class="t2" text-anchor="middle">F(k, 100)</text>
<rect class="hot" x="472" y="246" width="64" height="30" rx="5"/>
<text x="504" y="266" class="t2" text-anchor="middle">F(k, 101)</text>
<rect class="box" x="560" y="246" width="64" height="30" rx="5"/>
<text x="592" y="266" class="t2" text-anchor="middle">F(k, 110)</text>
<rect class="box" x="648" y="246" width="64" height="30" rx="5"/>
<text x="680" y="266" class="t2" text-anchor="middle">F(k, 111)</text>
</svg>
<figcaption>The GGM tree for 3-bit inputs. Each node applies the generator once and passes half of the output to each child. Evaluating at x = 101 follows one path, so an n-bit input costs n calls to G, although the tree defines 2ⁿ outputs. Publishing an inner node reveals all leaves below it and nothing else, which is the basis of puncturable and constrained PRFs.</figcaption>
</figure>

The proof is a hybrid argument: replace the outputs of $G$ by random strings one level at a time. A **pseudorandom permutation** is a PRF that is an efficiently invertible bijection; Luby–Rackoff (1988) showed three Feistel rounds of a PRF give a PRP and four give a *strong* PRP. Block ciphers such as AES are modeled as strong PRPs. That is an assumption supported by cryptanalysis, not by a reduction.

### From PRFs to encryption and authentication

A PRF gives CPA-secure encryption directly: choose a fresh random $r$ and send $(r,\ F_k(r) \oplus m)$. Counter mode is the multi-block version, $c_i = F_k(r + i) \oplus m_i$. A PRF on variable-length inputs is also a secure MAC.

Confidentiality alone is not enough against active attackers, so practice uses **authenticated encryption (AE)**. Bellare and Namprempre (2000) showed that **encrypt-then-MAC** with an IND-CPA cipher and a strongly unforgeable MAC is IND-CCA2 secure and has ciphertext integrity, whereas MAC-then-encrypt and encrypt-and-MAC are not generically secure. Deployed AEAD modes (AES-GCM, ChaCha20-Poly1305) are nonce-based; they are secure only if a nonce is never reused under a key, and nonce-misuse-resistant designs (AES-GCM-SIV, RFC 8452) limit the damage when that fails.

## Security notions for encryption

### Semantic security and IND-CPA

Goldwasser and Micali (1984) defined encryption security as: whatever an efficient adversary can compute about the plaintext given the ciphertext, it can compute without it (apart from the length). This **semantic security** is hard to use in proofs, so they also gave an equivalent game-based form.

**Definition (IND-CPA).**

1. The challenger generates keys; the adversary gets the public key (or, in the symmetric setting, an encryption oracle).
2. The adversary submits equal-length messages $m_0, m_1$.
3. The challenger picks $b \leftarrow \{0,1\}$ and returns $c^{*} = \mathrm{Enc}(m_b)$.
4. The adversary, with continued oracle access, outputs $b'$.

Its advantage is $\left| \Pr[b' = b] - \tfrac{1}{2} \right|$; the scheme is IND-CPA secure if this is negligible for every PPT adversary.

A direct consequence: **encryption must be randomized** (or stateful). Deterministic encryption fails IND-CPA, since the adversary can encrypt $m_0$ itself and compare with $c^{*}$.

### Stronger notions

Active attackers can submit modified ciphertexts and watch how the receiver reacts. This is the basis of Bleichenbacher's 1998 attack on RSA PKCS#1 v1.5 and of CBC padding-oracle attacks. **IND-CCA2** models this by giving the adversary a decryption oracle for every ciphertext except $c^{*}$, before and after the challenge. It is equivalent to **non-malleability** under the same attack (NM-CCA2) and is the standard target for public-key encryption and KEMs.

```mermaid
flowchart LR
    AE["AE<br/>(IND-CPA + INT-CTXT)"] --> CCA2["IND-CCA2<br/>= NM-CCA2"]
    CCA2 --> CCA1["IND-CCA1<br/>(decryption oracle<br/>before challenge only)"]
    CCA1 --> CPA["IND-CPA<br/>= semantic security"]
    CPA --> OW["OW-CPA<br/>(one-wayness)"]
```

Arrows point from stronger to weaker notions; each implication is strict.

### Worked reduction: ElGamal is IND-CPA under DDH

ElGamal over $\mathbb{G} = \langle g \rangle$ of prime order $q$: the secret key is $x \leftarrow \mathbb{Z}_q$ and the public key $h = g^x$. To encrypt $m \in \mathbb{G}$, choose $r \leftarrow \mathbb{Z}_q$ and output $(g^r,\ h^r \cdot m)$.

**Claim.** If DDH holds in $\mathbb{G}$, ElGamal is IND-CPA secure.

**Reduction.** On a DDH instance $(g^a, g^b, T)$, give the adversary the public key $h = g^a$. When it submits $(m_0, m_1)$, choose $\beta \leftarrow \{0,1\}$ and return $(g^b,\ T \cdot m_\beta)$. Output 1 ("real DH triple") if the adversary's guess equals $\beta$.

- If $T = g^{ab}$, the challenge is a correctly distributed encryption of $m_\beta$ with $r = b$, so the adversary guesses $\beta$ with probability $\tfrac12 + \varepsilon$.
- If $T$ is uniform, $T \cdot m_\beta$ is uniform and independent of $\beta$, so the guess is right with probability exactly $\tfrac12$.

The two probabilities differ by $\varepsilon$, so the reduction distinguishes DDH triples with advantage $\varepsilon$ and is tight. ElGamal is malleable (multiplying the second component by $g$ multiplies the plaintext by $g$), so it is *not* IND-CCA2. That is what the Fujisaki–Okamoto transform below repairs.

## Key encapsulation and hybrid encryption

Public-key encryption is almost never used to encrypt data directly. Instead a **key encapsulation mechanism (KEM)** transports a random symmetric key, and an AEAD scheme encrypts the payload (the KEM/DEM paradigm of Cramer and Shoup). Every NIST post-quantum encryption standard is specified as a KEM.

**Definition (KEM).** A KEM is a triple of algorithms:

- $\mathrm{KeyGen}() \to (ek, dk)$
- $\mathrm{Encaps}(ek) \to (K, c)$: a fresh shared key $K$ and its encapsulation $c$
- $\mathrm{Decaps}(dk, c) \to K$

It is **IND-CCA2 secure** if no PPT adversary with a decapsulation oracle (for ciphertexts other than $c^{*}$) can distinguish the real $K^{*}$ encapsulated in $c^{*}$ from a uniform key.

**The Fujisaki–Okamoto transform** turns an IND-CPA (or merely one-way) public-key encryption scheme into an IND-CCA2 KEM in the random-oracle model. The encryption randomness is derived by hashing the message, $r = G(m)$; decapsulation decrypts and then *re-encrypts* to check that $c$ was honestly formed. On failure, the modern "implicit rejection" variant returns a pseudorandom key derived from a secret value and $c$ rather than an error, so an attacker learns nothing from malformed ciphertexts. ML-KEM uses this variant; its QROM security analysis (Hofheinz–Hövelmanns–Kiltz 2017 and later work) is part of why it was standardized.

A KEM is also a drop-in replacement for Diffie–Hellman in key exchange, which is how post-quantum security is being added to TLS 1.3 and SSH today (see [Migration in practice](#migration-in-practice)).

## The random-oracle model

Many efficient schemes, including RSA-OAEP, RSA-PSS, Schnorr and EdDSA signatures, and Fujisaki–Okamoto KEMs, have no known proof from standard assumptions alone. The **random-oracle model** (Bellare–Rogaway, 1993) makes such proofs possible by idealizing the hash function.

**The random-oracle model (ROM).** Every party, including the adversary, can evaluate $H$ only by querying an oracle that returns an independent uniform value for each new input and repeats earlier answers. In a proof, the reduction implements the oracle: it **observes** every query the adversary makes and may **program** answers adaptively, as long as they remain uniformly distributed.

Observability lets a reduction extract a value the adversary must have hashed; programmability lets it plant its challenge inside a hash output.

**Fiat–Shamir transform (1986).** A public-coin three-move identification protocol ($\Sigma$-protocol) with commitment $a$, challenge $c$, and response $z$ becomes a signature scheme by setting

$$c = H(\text{public key} \,\|\, a \,\|\, m).$$

In the ROM, the reduction simulates signatures by choosing $c$ and $z$ first and programming $H$; the **forking lemma** (Pointcheval–Stern, 2000) rewinds a forger to obtain two valid transcripts with the same $a$ and different $c$, from which special soundness extracts the secret key. Schnorr signatures, EdDSA, and ML-DSA are all instances.

### Limitations

The ROM is a heuristic. Canetti, Goldreich, and Halevi (1998) built contrived schemes that are secure in the ROM but insecure for **every** concrete hash function. For decades such counterexamples were considered artificial. In 2025, Khovratovich, Rothblum, and Soukhanov showed a practical attack on the Fiat–Shamir version of a standard GKR-based succinct argument (CRYPTO 2025): for any concrete hash function, they produced accepting proofs of false statements. The protocol was not contrived, which makes the gap between the ROM and real hash functions a practical concern for succinct proof systems.

For post-quantum schemes the relevant model is the **quantum random-oracle model (QROM)** (Boneh et al., 2011), in which the adversary can query $H$ in superposition. Recording queries and rewinding do not work directly there, so ROM proofs must be redone, for example with Zhandry's compressed-oracle technique (2019) or the measure-and-reprogram technique of Don, Fehr, Majenz, and Schaffner (2019).

## Zero-knowledge proofs

A zero-knowledge proof (Goldwasser–Micali–Rackoff, 1985) lets a prover $P$ convince a verifier $V$ that $x \in L$ without revealing anything beyond that fact.

**Definition (zero-knowledge interactive proof).** An interactive protocol $(P, V)$ for a language $L$ is a **zero-knowledge proof** if:

- **Completeness:** for $x \in L$, honest $V$ accepts honest $P$ with probability at least $1 - \mathrm{negl}$.
- **Soundness:** for $x \notin L$, no prover, even a computationally unbounded one, makes $V$ accept except with negligible probability. (If soundness holds only against efficient provers, the protocol is an **argument**.)
- **Zero knowledge:** for every PPT verifier $V^{*}$ there is a PPT **simulator** $\mathcal{S}$ that, without the witness, outputs transcripts indistinguishable from real interactions between $P$ and $V^{*}$.

The simulator is the core of the definition: if a verifier could have produced the transcript on its own, seeing it taught the verifier nothing.

### Example: graph isomorphism

To prove $G_1 = \pi(G_0)$ without revealing $\pi$:

```mermaid
sequenceDiagram
    participant P as Prover (knows pi)
    participant V as Verifier
    P->>V: H = sigma(G1) for random permutation sigma
    V->>P: challenge bit b
    P->>V: rho with rho(Gb) = H
    Note over P: b = 1: rho = sigma<br/>b = 0: rho = sigma composed with pi
    Note over V: accept iff rho(Gb) = H
```

- **Soundness.** If $G_0$ and $G_1$ are not isomorphic, $H$ is isomorphic to at most one of them, so a cheating prover fails with probability $1/2$ per round; $k$ sequential rounds give soundness error $2^{-k}$.
- **Zero knowledge.** The simulator guesses $b$ first, sets $H = \rho(G_b)$ for random $\rho$, and rewinds $V^{*}$ whenever its challenge differs from the guess. The output is distributed exactly as a real transcript (perfect ZK), and $\pi$ is never used.

**Theorem (Goldreich–Micali–Wigderson, 1986).** If one-way functions exist, every language in NP has a computational zero-knowledge proof.

The proof gives a ZK protocol for graph 3-coloring using commitments (built from a OWF) and applies NP-completeness. Anything efficiently verifiable can be proved in zero knowledge.

### Example: proving knowledge of a discrete logarithm

Schnorr's protocol proves knowledge of $x$ with $h = g^x$ in a group of prime order $q$. The prover sends $a = g^r$ for random $r$, receives a challenge $c$, and answers $z = r + cx \bmod q$. The verifier checks $g^z = a \cdot h^c$.

Take the subgroup of order $q = 11$ in $\mathbb{Z}_{23}^{*}$ with $g = 4$, and the secret $x = 7$, so $h = 4^7 \bmod 23 = 8$.

| | $r$ | $a = g^r$ | $c$ | $z$ | $g^z$ | $a h^c$ |
|---|---|---|---|---|---|---|
| Run 1 | 5 | 12 | 3 | 4 | 3 | 3 |
| Run 2 | 5 | 12 | 9 | 2 | 16 | 16 |

- **Special soundness.** The two runs share $a$, and anyone holding both can compute $x = (z_1 - z_2)/(c_1 - c_2) = 2/(-6) = 7 \pmod{11}$. So a prover who can answer two challenges for the same $a$ must know $x$. A signer who reuses $r$ leaks the key the same way; that mistake exposed the PlayStation 3 signing key (ECDSA) in 2010.
- **Zero knowledge for an honest verifier.** Choose $c$ and $z$ first and set $a = g^z h^{-c}$. The result has the same distribution as a real transcript, and no secret was used. Order matters: in a real run $a$ is fixed before $c$ is known.

Hashing to obtain $c$ turns this protocol into the Schnorr signature, which is the [Fiat–Shamir transform](#the-random-oracle-model) in its simplest form.

### Modern proof systems

| Property | Meaning |
|---|---|
| Proof of knowledge | An extractor can recover the witness from any successful prover, so the prover *knows* a witness rather than merely that one exists. |
| Non-interactive (NIZK) | A single message, using a common reference string or Fiat–Shamir. |
| Succinct (SNARK) | Proof size and verification time polylogarithmic in the computation (or constant). |
| Transparent | No trusted setup; all verifier randomness is public. |

Most deployed systems combine a **polynomial interactive oracle proof** (the information-theoretic core, e.g. PLONK-style arithmetization or AIR constraints) with a **polynomial commitment scheme** (the cryptographic compiler), then apply Fiat–Shamir.

| Family | Examples | Setup | Assumption | Post-quantum? |
|---|---|---|---|---|
| Pairing-based SNARKs | Groth16, PLONK with KZG | Trusted (per-circuit or universal) | Pairing assumptions | No |
| Hash-based / FRI | STARKs, Plonky2/3 | Transparent | Collision-resistant hashing (ROM) | Plausibly |
| Folding / accumulation | Nova and successors | Varies | Discrete log or lattices | Depends on instantiation |
| Lattice-based | LaBRADOR, and others | Transparent | Module-SIS/LWE | Plausibly |

Succinct proofs are used for blockchain rollups, zero-knowledge virtual machines that prove execution of arbitrary programs, and privacy-preserving credentials.

## Post-quantum cryptography

### The quantum threat

On a large fault-tolerant quantum computer, **Shor's algorithm** (1994) factors integers and computes discrete logarithms, including on elliptic curves, in polynomial time. That breaks RSA, finite-field and elliptic-curve Diffie–Hellman, ECDSA, and EdDSA. **Grover's algorithm** gives only a quadratic speedup for key search, and it parallelizes poorly, so symmetric primitives survive with at most a size increase; NIST continues to treat AES-128 as adequate for category 1. See [Quantum Algorithms Research](../quantum-algorithms-research/) for both algorithms.

Resource estimates keep falling. All of them assume error-corrected machines far beyond today's.

| Year | Target | Physical qubits | Time | Source |
|---|---|---|---|---|
| 2019 | RSA-2048 | 20 million | 8 hours | Gidney and Ekerå |
| 2025 | RSA-2048 | Under 1 million | Under a week | Gidney |
| 2026 | RSA-2048 | Under 100,000 | About a month | Webster et al., using quantum LDPC codes whose long-range connections have not been built at scale |
| 2026 | 256-bit elliptic curve | Under 500,000 | Minutes | Babbush et al. (Google) |

Elliptic curves are now the easier quantum target, because their keys are shorter.

> **Harvest now, decrypt later.** An adversary can record encrypted traffic today and decrypt it once a quantum computer exists. Key exchange protecting data with a long confidentiality lifetime must therefore migrate *before* such a machine is built. Signatures are less urgent (a forged signature requires a quantum computer at signing time) except where keys are long-lived and hard to rotate, such as firmware roots of trust and certificate authorities.
{: .key }

### Standardization

| Date | Event |
|---|---|
| Dec 2016 | NIST opens the PQC call for proposals (69 complete submissions in round 1) |
| Jul 2022 | Kyber, Dilithium, Falcon, and SPHINCS+ selected; four KEMs advance to round 4 |
| Jul 2022 | Castryck–Decru break SIKE, a round-4 candidate, in about an hour on one core |
| Aug 2024 | **FIPS 203 (ML-KEM)**, **FIPS 204 (ML-DSA)**, and **FIPS 205 (SLH-DSA)** published |
| Mar 2025 | **HQC** selected as a code-based backup KEM; BIKE dropped, Classic McEliece deferred pending ISO standardization |
| Aug 2025 | Draft **FIPS 206 (FN-DSA, from Falcon)** submitted for approval; still unpublished in December 2026 |
| May 2026 | Additional-signatures process advances nine schemes to round 3: FAEST, HAWK, MAYO, MQOM, QR-UOV, SDitH, SNOVA, SQIsign, UOV |
| Jul 2026 | HAWK withdrawn by its authors after a new key-recovery attack |
| Aug 2026 | RFC 10024 standardizes the hybrid groups for TLS 1.3, including `X25519MLKEM768` |
| Oct 2026 | **NIST IR 8547** final: all quantum-vulnerable public-key algorithms deprecated after 2030 and disallowed after 2035 |

The additional-signatures track exists to diversify away from lattices and to find schemes with smaller signatures than ML-DSA or SLH-DSA. Its third round is expected to last about two years. The final IR 8547 is stricter than its 2024 draft, which had deprecated only 112-bit strengths in 2030; P-256, Ed25519 and RSA-3072 now have the same date.

### Lattice-based: ML-KEM, ML-DSA, FN-DSA

- **ML-KEM** (Kyber) is an IND-CPA Module-LWE encryption scheme compiled into an IND-CCA2 KEM with the Fujisaki–Okamoto transform. ML-KEM-768 (category 3) has a 1184-byte encapsulation key and a 1088-byte ciphertext, and runs faster than X25519 on common hardware.
- **ML-DSA** (Dilithium) is a Fiat–Shamir-with-aborts signature over Module-LWE/SIS: the signer rejects and retries any signature whose distribution would leak the key. ML-DSA-65 has a 1952-byte public key and 3309-byte signatures.
- **FN-DSA** (Falcon) is a hash-and-sign scheme over NTRU lattices using a trapdoor and discrete Gaussian sampling. It has the smallest lattice signatures (about 666 bytes at level 1) but the original design uses floating-point arithmetic, which is difficult to make constant-time and identical across platforms. In September 2026 NIST said that it plans a draft standard with fixed-point arithmetic for key generation and signing instead.

### Code-based: HQC and Classic McEliece

Decoding a random linear code is NP-hard in the worst case, and McEliece's 1978 cryptosystem remains unbroken. In McEliece the public key is a disguised generator matrix of a binary Goppa code, and a ciphertext is a codeword plus a weight-$t$ error:

$$\mathbf{c} = \mathbf{m} G_{\text{pub}} + \mathbf{e}, \qquad G_{\text{pub}} = S G P, \qquad \mathrm{wt}(\mathbf{e}) = t.$$

Only the holder of the secret $S$, $G$, and $P$ can decode efficiently. The cost is size: the smallest Classic McEliece public key is about 261 KB, though ciphertexts are only 96–208 bytes. **HQC** (Hamming Quasi-Cyclic) instead uses quasi-cyclic codes with a public decoder, giving keys of a few kilobytes. NIST chose HQC as a backup to ML-KEM that does not depend on lattices. Classic McEliece is being standardized through ISO instead.

### Hash-based: SLH-DSA, XMSS, LMS

This is the most conservative family: security depends only on properties of a hash function such as second-preimage resistance.

- **One-time signatures** (Lamport, Winternitz) reveal parts of the secret key when they sign, so each key signs only once.
- **Merkle trees** authenticate many one-time keys under one root, giving **stateful** schemes (XMSS, RFC 8391; LMS, RFC 8554; both in NIST SP 800-208). Reusing a one-time key breaks security, so the signer must never lose track of its state.
- **SLH-DSA** (SPHINCS+) uses a hypertree of Merkle trees plus a few-time scheme and picks leaves pseudorandomly, making it **stateless**. Public keys are 32–64 bytes; signatures run from about 7.9 KB (128s, slow) to about 49 KB (256f, fast).

Stateful schemes are recommended by NSA's CNSA 2.0 for firmware and software signing, where state can be managed carefully.

### Isogeny-based: the SIKE break

Isogeny cryptography works with maps between supersingular elliptic curves. SIDH/SIKE offered the smallest keys of any KEM candidate, but in 2022 Castryck and Decru recovered SIKE keys in polynomial time by exploiting the auxiliary torsion-point images that SIDH publishes, using a 1997 theorem of Kani on abelian surfaces. SIKE was withdrawn.

The break does not apply to schemes that do not reveal torsion points. **SQIsign** has the smallest combined public-key-plus-signature size of any post-quantum signature (148-byte signatures at category 1) and reached round 3 of the additional-signatures process in 2026, though signing remains comparatively slow. The SIKE episode shows why it helps to standardize several schemes built on unrelated assumptions.

### Comparison

<figure class="fig fig--wide">
<svg viewBox="0 0 720 424" role="img" aria-label="Public key and ciphertext or signature sizes in bytes on a logarithmic scale for classical and post-quantum schemes">
<path class="grid" d="M263.3 30V372"/>
<text x="263.3" y="390" class="t2" text-anchor="middle">100 B</text>
<path class="grid" d="M346.7 30V372"/>
<text x="346.7" y="390" class="t2" text-anchor="middle">1 KB</text>
<path class="grid" d="M430 30V372"/>
<text x="430" y="390" class="t2" text-anchor="middle">10 KB</text>
<path class="grid" d="M513.3 30V372"/>
<text x="513.3" y="390" class="t2" text-anchor="middle">100 KB</text>
<path class="edge dash" d="M361.3 30V372"/>
<text x="367.3" y="24" class="t2">one 1,500-byte packet</text>
<text x="10" y="52" class="th">Key establishment</text>
<text x="195" y="82" class="t2" text-anchor="end">X25519</text>
<rect class="f1" x="216.6" y="72.5" width="11" height="11" rx="1"/>
<circle class="f2" cx="222.1" cy="78" r="5.5"/>
<text x="630" y="82" class="tm" text-anchor="end">32</text>
<text x="708" y="82" class="tm" text-anchor="end">32</text>
<text x="195" y="112" class="t2" text-anchor="end">ML-KEM-768</text>
<path class="edge" d="M349.7 108H352.8"/>
<rect class="f1" x="347.3" y="102.5" width="11" height="11" rx="1"/>
<circle class="f2" cx="349.7" cy="108" r="5.5"/>
<text x="630" y="112" class="tm" text-anchor="end">1,184</text>
<text x="708" y="112" class="tm" text-anchor="end">1,088</text>
<text x="195" y="142" class="t2" text-anchor="end">HQC-1</text>
<path class="edge" d="M375.9 138H400.6"/>
<rect class="f1" x="370.4" y="132.5" width="11" height="11" rx="1"/>
<circle class="f2" cx="400.6" cy="138" r="5.5"/>
<text x="630" y="142" class="tm" text-anchor="end">2,241</text>
<text x="708" y="142" class="tm" text-anchor="end">4,433</text>
<text x="195" y="172" class="t2" text-anchor="end">Classic McEliece 348864</text>
<path class="edge" d="M261.9 168H548.1"/>
<rect class="f1" x="542.6" y="162.5" width="11" height="11" rx="1"/>
<circle class="f2" cx="261.9" cy="168" r="5.5"/>
<text x="630" y="172" class="tm" text-anchor="end">261,120</text>
<text x="708" y="172" class="tm" text-anchor="end">96</text>
<text x="10" y="210" class="th">Signatures</text>
<text x="195" y="240" class="t2" text-anchor="end">Ed25519</text>
<path class="edge" d="M222.1 236H247.2"/>
<rect class="f1" x="216.6" y="230.5" width="11" height="11" rx="1"/>
<circle class="f2" cx="247.2" cy="236" r="5.5"/>
<text x="630" y="240" class="tm" text-anchor="end">32</text>
<text x="708" y="240" class="tm" text-anchor="end">64</text>
<text x="195" y="270" class="t2" text-anchor="end">SQIsign level 1</text>
<path class="edge" d="M247.7 266H277.5"/>
<rect class="f1" x="242.2" y="260.5" width="11" height="11" rx="1"/>
<circle class="f2" cx="277.5" cy="266" r="5.5"/>
<text x="630" y="270" class="tm" text-anchor="end">65</text>
<text x="708" y="270" class="tm" text-anchor="end">148</text>
<text x="195" y="300" class="t2" text-anchor="end">FN-DSA-512</text>
<path class="edge" d="M332 296H342.7"/>
<rect class="f1" x="337.2" y="290.5" width="11" height="11" rx="1"/>
<circle class="f2" cx="332" cy="296" r="5.5"/>
<text x="630" y="300" class="tm" text-anchor="end">897</text>
<text x="708" y="300" class="tm" text-anchor="end">666</text>
<text x="195" y="330" class="t2" text-anchor="end">ML-DSA-65</text>
<path class="edge" d="M370.9 326H390"/>
<rect class="f1" x="365.4" y="320.5" width="11" height="11" rx="1"/>
<circle class="f2" cx="390" cy="326" r="5.5"/>
<text x="630" y="330" class="tm" text-anchor="end">1,952</text>
<text x="708" y="330" class="tm" text-anchor="end">3,309</text>
<text x="195" y="360" class="t2" text-anchor="end">SLH-DSA-128s</text>
<path class="edge" d="M222.1 356H421.3"/>
<rect class="f1" x="216.6" y="350.5" width="11" height="11" rx="1"/>
<circle class="f2" cx="421.3" cy="356" r="5.5"/>
<text x="630" y="360" class="tm" text-anchor="end">32</text>
<text x="708" y="360" class="tm" text-anchor="end">7,856</text>
<text x="630" y="24" class="t2" text-anchor="end">key</text>
<text x="708" y="24" class="t2" text-anchor="end">ct or sig</text>
<rect class="f1" x="205" y="403" width="11" height="11" rx="1"/>
<text x="222" y="413" class="t2">public key</text>
<circle class="f2" cx="320" cy="408.5" r="5.5"/>
<text x="332" y="413" class="t2">ciphertext or signature</text>
</svg>
<figcaption>What the transition costs on the wire, in bytes on a log scale. ML-KEM fits a handshake in a few packets, and it adds about 2.3 KB to a TLS exchange. Signatures are harder: a certificate chain carries several of them, and a key plus signature takes about one packet with FN-DSA, three and a half with ML-DSA, and a small fraction of one with SQIsign.</figcaption>
</figure>

The same data with status and parameter sets (HQC sizes follow the round-4 submission as updated in 2025 and may change in the draft standard):

| Scheme | Family | Status (Dec 2026) | Public key | Ciphertext / signature |
|---|---|---|---|---|
| ML-KEM-768 | Module-LWE | FIPS 203 | 1184 B | 1088 B |
| HQC-1 | Quasi-cyclic codes | Selected 2025; draft FIPS 207 pending | ~2.2 KB | ~4.4 KB |
| Classic McEliece 348864 | Goppa codes | Deferred by NIST; ISO track | ~261 KB | 96 B |
| ML-DSA-65 | Module-LWE/SIS | FIPS 204 | 1952 B | 3309 B |
| FN-DSA-512 | NTRU lattices | Draft FIPS 206 pending | 897 B | ~666 B |
| SLH-DSA-128s | Hash functions | FIPS 205 | 32 B | 7856 B |
| SQIsign (level I) | Isogenies | Round 3, additional signatures | 65 B | 148 B |
| *Classical:* X25519 / Ed25519 | Elliptic curves | Quantum-vulnerable | 32 B | 32 B / 64 B |

### Migration in practice

Deployment is running ahead of mandates by using **hybrid** key exchange: a classical and a post-quantum shared secret are combined, so the result is secure if *either* component is. Chrome, Firefox, Cloudflare, and other large operators enabled the `X25519MLKEM768` TLS 1.3 group in 2024–2025, and RFC 10024 standardized it in August 2026. OpenSSL 3.5 (April 2025) added ML-KEM, ML-DSA, and SLH-DSA. OpenSSH 10.0 (April 2025) made the hybrid `mlkem768x25519-sha256` its default key exchange, and version 10.1 warns when a connection has no post-quantum protection.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    C->>S: ClientHello, key_share X25519MLKEM768:<br/>ML-KEM encapsulation key + X25519 public key
    Note over S: ML-KEM Encaps(ek) gives (K1, ct)<br/>X25519 gives K2
    S->>C: ServerHello, key_share:<br/>ML-KEM ciphertext ct + X25519 public key
    Note over C: ML-KEM Decaps(dk, ct) gives K1<br/>X25519 gives K2
    Note over C,S: TLS 1.3 key schedule (HKDF) over K1 concatenated with K2
```

Signatures and certificates move more slowly, because post-quantum signatures are larger and changing the PKI needs coordination across CAs, browsers, and hardware. For the public web, Chrome announced in February 2026 that it does not plan to add ordinary X.509 certificates with post-quantum signatures to its root store. It is developing **Merkle Tree Certificates** instead, in which one signature covers a large batch of certificates and each site sends a short inclusion proof.

Policy sets the outer dates: IR 8547 as above, Executive Order 14412 for US federal high-value systems (key establishment by the end of 2030, signatures by the end of 2031), and the NSA's CNSA 2.0 suite for national security systems (ML-KEM-1024, ML-DSA-87, and LMS or XMSS for firmware). A practical order of work is in [Applied Cryptography](../../technology/cybersecurity/cryptography.html#migration-timeline).

## Open problems and frontiers

- **Do one-way functions exist?** Still open. Liu and Pass (2020) showed OWFs exist if and only if a time-bounded version of Kolmogorov complexity is mildly hard on average, tying cryptography to meta-complexity.
- **Confidence in post-quantum assumptions.** Lattice and code assumptions have a shorter cryptanalytic history than factoring. In April 2024 a claimed polynomial-time quantum algorithm for LWE (Chen) was withdrawn within about ten days after a bug was found. In July 2026 a real attack roughly halved the lattice block size needed to recover a HAWK key, and the scheme was withdrawn. That attack was found largely by an AI model and confirmed by the HAWK team; it exploits structure specific to HAWK and does not carry over to ML-KEM, ML-DSA or FN-DSA.
- **Indistinguishability obfuscation.** Jain, Lin, and Sahai (2021) built iO from well-founded assumptions (LWE, LPN over prime fields, a PRG in $\mathrm{NC}^0$, and a bilinear-map assumption); their 2022 follow-up removed LWE. iO implies a large part of cryptography, but the construction is far from practical and not post-quantum.
- **Fully homomorphic encryption.** Since Gentry (2009), FHE schemes built on LWE and Ring-LWE (BGV, BFV, CKKS for approximate arithmetic, TFHE for fast bootstrapping) have gone from theoretical to usable for specific workloads. Bootstrapping cost and hardware acceleration are active areas.
- **Closing the ROM gap.** Efficient standard-model constructions matching ROM schemes, tight QROM proofs for deployed schemes, and sound Fiat–Shamir instantiations for succinct arguments after the 2025 attacks.
- **Post-quantum signatures that fit.** ML-DSA and SLH-DSA signatures are too large for some protocols (certificate chains, DNSSEC, constrained devices); that is the main motivation for the additional-signatures process.

## References

1. Katz, J., & Lindell, Y. (2020). *Introduction to Modern Cryptography*, 3rd ed. CRC Press.
2. Goldreich, O. (2001, 2004). *Foundations of Cryptography*, Vols. I–II. Cambridge University Press.
3. Boneh, D., & Shoup, V. *A Graduate Course in Applied Cryptography* (online draft, v0.6).
4. Goldwasser, S., & Micali, S. (1984). "Probabilistic Encryption." *JCSS* 28(2).
5. Goldreich, O., & Levin, L. (1989). "A Hard-Core Predicate for All One-Way Functions." *STOC*.
6. Goldreich, O., Goldwasser, S., & Micali, S. (1986). "How to Construct Random Functions." *JACM* 33(4).
7. Håstad, J., Impagliazzo, R., Levin, L., & Luby, M. (1999). "A Pseudorandom Generator from any One-way Function." *SIAM J. Comput.* 28(4).
8. Goldwasser, S., Micali, S., & Rackoff, C. (1989). "The Knowledge Complexity of Interactive Proof Systems." *SIAM J. Comput.* 18(1).
9. Goldreich, O., Micali, S., & Wigderson, A. (1991). "Proofs that Yield Nothing But Their Validity." *JACM* 38(3).
10. Bellare, M., & Rogaway, P. (1993). "Random Oracles Are Practical." *CCS*.
11. Canetti, R., Goldreich, O., & Halevi, S. (2004). "The Random Oracle Methodology, Revisited." *JACM* 51(4).
12. Bellare, M., & Namprempre, C. (2000). "Authenticated Encryption: Relations among Notions and Analysis of the Generic Composition Paradigm." *ASIACRYPT*.
13. Fujisaki, E., & Okamoto, T. (1999). "Secure Integration of Asymmetric and Symmetric Encryption Schemes." *CRYPTO*.
14. Regev, O. (2009). "On Lattices, Learning with Errors, Random Linear Codes, and Cryptography." *JACM* 56(6).
15. Shor, P. (1997). "Polynomial-Time Algorithms for Prime Factorization and Discrete Logarithms on a Quantum Computer." *SIAM J. Comput.* 26(5).
16. Castryck, W., & Decru, T. (2023). "An Efficient Key Recovery Attack on SIDH." *EUROCRYPT*.
17. Liu, Y., & Pass, R. (2020). "On One-way Functions and Kolmogorov Complexity." *FOCS*.
18. Jain, A., Lin, H., & Sahai, A. (2021). "Indistinguishability Obfuscation from Well-Founded Assumptions." *STOC*.
19. Gidney, C. (2025). "How to factor 2048 bit RSA integers with less than a million noisy qubits." arXiv:2505.15917.
20. Webster, P., et al. (2026). "The Pinnacle Architecture: Reducing the cost of breaking RSA-2048 to 100 000 physical qubits using quantum LDPC codes." arXiv:2602.11457.
21. Babbush, R., et al. (2026). "Securing Elliptic Curve Cryptocurrencies against Quantum Vulnerabilities." IACR ePrint 2026/625.
22. Khovratovich, D., Rothblum, R. D., & Soukhanov, L. (2025). "How to Prove False Statements: Practical Attacks on Fiat-Shamir." *CRYPTO*. IACR ePrint 2025/118.
23. NIST (2024). FIPS 203 (ML-KEM), FIPS 204 (ML-DSA), FIPS 205 (SLH-DSA).
24. NIST (2026). IR 8547, "Transition to Post-Quantum Cryptography Standards."

## See also

- [Applied Cryptography](../../technology/cybersecurity/cryptography.html): choosing and using these primitives, TLS, and key management
- [Quantum Algorithms Research](../quantum-algorithms-research/): how Shor's and Grover's algorithms work
- [Computational Complexity Theory](../complexity-theory/): P vs NP, reductions, and interactive proofs
- [Information & Coding Theory](../information-coding-theory/): the error-correcting codes behind McEliece and HQC
- [Distributed Systems Theory](../distributed-systems-theory/): Byzantine agreement and what signatures buy there
