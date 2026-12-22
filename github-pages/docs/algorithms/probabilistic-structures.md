---
layout: docs
title: "Algorithms: Probabilistic Data Structures"
description: "Bloom and cuckoo filters, Count-Min, HyperLogLog, quantile sketches, MinHash, skip lists and reservoir sampling, with their error formulas derived."
permalink: /docs/algorithms/probabilistic-structures.html
---

An exact set of a billion 64-bit identifiers needs at least 8 GB. If you can accept being wrong 1% of the time about membership, 1.2 GB will do; if you only want to know how many distinct identifiers there are, to within about 1%, 12 kB is enough. The structures on this page make that trade, and each comes with a formula that says how large the error is and what it costs to shrink it.

| Structure | Question | Error | Space | Mergeable |
|---|---|---|---|---|
| [Bloom filter](#bloom-filters) | Have I seen $x$? | False positives, rate $\varepsilon$ | $1.44\log_2(1/\varepsilon)$ bits per key | Yes (OR) |
| [Cuckoo filter](#cuckoo-filters) | The same, with deletion | False positives | about $(\log_2(1/\varepsilon)+3)/0.95$ bits per key | Not simply |
| [Count-Min](#count-min-sketch) | How often have I seen $x$? | Overestimates by at most $\varepsilon N$ | $(e/\varepsilon)\ln(1/\delta)$ counters | Yes (add) |
| [HyperLogLog](#hyperloglog) | How many distinct items? | Relative, $1.04/\sqrt m$ | $m$ registers of 6 bits | Yes (maximum) |
| [KLL, t-digest](#quantile-sketches) | What is the 99th percentile? | In rank | A few kB | Yes |
| [MinHash](#minhash-and-locality-sensitive-hashing) | How similar are two sets? | Absolute, at most $1/(2\sqrt k)$ | $k$ hash values per set | Yes (minimum) |
| [Skip list](#skip-lists) | Ordered map | None; time is random | $1/(1-p)$ pointers per key | No |
| [Reservoir](#reservoir-sampling) | A uniform sample of a stream | Sampling error only | $k$ items | Yes, with random tags |

The errors in the table come from random hash functions or coin flips, not from the data. The derivations below assume hashes that behave like independent uniform random values, which good non-cryptographic hashes approximate well on data chosen without knowledge of the hash. An attacker who knows the function can choose keys that collide; use a secret seed when inputs are untrusted.

**Mergeable** means that sketches of two streams combine into the sketch of the concatenated stream, with the same guarantee. This is what makes them practical at scale: every machine, or every minute, keeps its own small sketch, and any roll-up is computed later. Merging requires the same parameters and the same hash seed.

## Bloom filters

A Bloom filter is an array of $m$ bits, all zero at first, with $k$ hash functions. To insert a key, set its $k$ bits. To query, look at its $k$ bits: if any is zero the key was certainly never inserted; if all are one, it probably was.

<figure class="fig">
<svg viewBox="0 0 720 284" role="img" aria-label="Bloom filter with 24 bits, two insertions and two queries">
<defs><marker id="ps-a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="box" x="36" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="49.5" y="139" text-anchor="middle">0</text>
<rect class="box" x="63" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="76.5" y="139" text-anchor="middle">0</text>
<rect class="w1" x="90" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="103.5" y="139" text-anchor="middle">1</text>
<rect class="box" x="117" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="130.5" y="139" text-anchor="middle">0</text>
<rect class="box" x="144" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="157.5" y="139" text-anchor="middle">0</text>
<rect class="box" x="171" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="184.5" y="139" text-anchor="middle">0</text>
<rect class="w1" x="198" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="211.5" y="139" text-anchor="middle">1</text>
<rect class="box" x="225" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="238.5" y="139" text-anchor="middle">0</text>
<rect class="box" x="252" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="265.5" y="139" text-anchor="middle">0</text>
<rect class="w1" x="279" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="292.5" y="139" text-anchor="middle">1</text>
<rect class="box" x="306" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="319.5" y="139" text-anchor="middle">0</text>
<rect class="box" x="333" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="346.5" y="139" text-anchor="middle">0</text>
<rect class="w1" x="360" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="373.5" y="139" text-anchor="middle">1</text>
<rect class="box" x="387" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="400.5" y="139" text-anchor="middle">0</text>
<rect class="box" x="414" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="427.5" y="139" text-anchor="middle">0</text>
<rect class="w1" x="441" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="454.5" y="139" text-anchor="middle">1</text>
<rect class="box" x="468" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="481.5" y="139" text-anchor="middle">0</text>
<rect class="box" x="495" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="508.5" y="139" text-anchor="middle">0</text>
<rect class="box" x="522" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="535.5" y="139" text-anchor="middle">0</text>
<rect class="w1" x="549" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="562.5" y="139" text-anchor="middle">1</text>
<rect class="box" x="576" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="589.5" y="139" text-anchor="middle">0</text>
<rect class="box" x="603" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="616.5" y="139" text-anchor="middle">0</text>
<rect class="box" x="630" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="643.5" y="139" text-anchor="middle">0</text>
<rect class="box" x="657" y="120" width="27" height="28" rx="0"/>
<text class="tm" x="670.5" y="139" text-anchor="middle">0</text>
<rect class="w1" x="168" y="14" width="84" height="28" rx="3"/>
<text x="210" y="33" text-anchor="middle">insert x</text>
<path class="edge" d="M210 42L103.5 118" marker-end="url(#ps-a1)"/>
<path class="edge" d="M210 42L292.5 118" marker-end="url(#ps-a1)"/>
<path class="edge" d="M210 42L454.5 118" marker-end="url(#ps-a1)"/>
<rect class="w1" x="428" y="14" width="84" height="28" rx="3"/>
<text x="470" y="33" text-anchor="middle">insert y</text>
<path class="edge" d="M470 42L211.5 118" marker-end="url(#ps-a1)"/>
<path class="edge" d="M470 42L373.5 118" marker-end="url(#ps-a1)"/>
<path class="edge" d="M470 42L562.5 118" marker-end="url(#ps-a1)"/>
<rect class="w2" x="148" y="226" width="84" height="28" rx="3"/>
<text x="190" y="245" text-anchor="middle">query z</text>
<path class="edge" d="M190 226L103.5 150" marker-end="url(#ps-a1)"/>
<path class="edge" d="M190 226L211.5 150" marker-end="url(#ps-a1)"/>
<path class="edge" d="M190 226L373.5 150" marker-end="url(#ps-a1)"/>
<rect class="w2" x="478" y="226" width="84" height="28" rx="3"/>
<text x="520" y="245" text-anchor="middle">query w</text>
<path class="edge" d="M520 226L292.5 150" marker-end="url(#ps-a1)"/>
<path class="edge" d="M520 226L508.5 150" marker-end="url(#ps-a1)"/>
<path class="edge" d="M520 226L562.5 150" marker-end="url(#ps-a1)"/>
<text class="t2" x="190" y="274" text-anchor="middle">all three bits set: “maybe” (false positive)</text>
<text class="t2" x="520" y="274" text-anchor="middle">bit 17 is 0: definitely absent</text>
</svg>
<figcaption>A Bloom filter with m = 24 bits and k = 3 hashes. Neither z nor w was inserted. The bits z needs were set by x and y between them, so the filter wrongly reports it.</figcaption>
</figure>

### Deriving the error rate

After $n$ insertions, $kn$ bit positions have been chosen at random. A given bit is still zero with probability

$$\left(1 - \frac1m\right)^{kn} \approx e^{-kn/m}.$$

A key that was never inserted is reported present when all $k$ of its bits are one:

$$\varepsilon \approx \left(1 - e^{-kn/m}\right)^k.$$

More hash functions check more bits but also fill the array faster. Put $p = e^{-kn/m}$, so $k = -(m/n)\ln p$ and $\ln \varepsilon = -(m/n)\,\ln p\,\ln(1-p)$. This is symmetric in $p$ and $1-p$ and is smallest at $p = 1/2$. **An optimal Bloom filter is half full**, with

$$k^* = \frac mn \ln 2, \qquad \varepsilon = 2^{-k^*}, \qquad \frac mn = \frac{\log_2(1/\varepsilon)}{\ln 2} \approx 1.44 \log_2\frac1\varepsilon.$$

A 1% error rate costs 9.6 bits per key with $k = 7$, whatever the size of the keys. Each further factor of 10 costs another 4.8 bits.

{% include lab.html id="bloom-filter" title="Bloom filter: measured against the formula" caption="Insert words or batches of random keys, then query a word you never inserted. The solid curve is the rate measured by querying 20,000 absent keys after each insertion; the dashed curve is the formula. Set k to 1 and then to 12 with the filter nearly full: both are worse than the best k." %}

The measured curve wobbles around the formula, because the formula is an average over hash functions and a real filter is one draw. It is also a slight underestimate, since it treats the bits as independent; the gap vanishes as $m$ grows.

### In practice

- **Overfilling is the usual failure.** A filter sized at 10 bits per key with $k = 7$ has $\varepsilon = 0.8\%$. At twice the planned load the rate is 14%. If $n$ is unknown, chain filters of growing size with shrinking error rates (a *scalable* Bloom filter).
- **Two hashes are enough.** Computing $h_1(x) + i\,h_2(x) \bmod m$ for $i = 0, \dots, k-1$ has the same asymptotic false positive rate as $k$ independent functions (Kirsch and Mitzenmacher, 2006).
- **Cache misses dominate.** Each query to a large filter may touch $k$ cache lines. A *blocked* filter keeps all $k$ bits inside one 64-byte line, for one miss per query and somewhat more space at the same error.
- **There is no deletion.** Clearing a bit may break another key. Counting filters replace bits by small counters, commonly 4 bits each, at four times the space.

The main use is to avoid expensive lookups for things that are not there. [LSM-tree storage engines](../technology/database-design/storage-internals.html) keep one filter per file so that most reads skip the disk. A false positive then costs one wasted read, never a wrong answer. Design for that property: the filter guards an exact source of truth.

## Cuckoo filters

Any structure that answers membership with false positive rate $\varepsilon$ needs at least $\log_2(1/\varepsilon)$ bits per key, so Bloom filters are 44% above the floor. A different approach stores a short **fingerprint** of each key, $f$ bits long, in a hash table.

In a cuckoo filter (Fan et al., 2014) each key has two candidate buckets, usually of four slots. If both are full, insertion evicts a resident fingerprint and moves it to its other bucket, possibly triggering a chain of moves. The filter no longer has the original key, so the other bucket must be computable from the fingerprint alone:

$$i_2 = i_1 \oplus \operatorname{hash}(\text{fingerprint}), \qquad i_1 = i_2 \oplus \operatorname{hash}(\text{fingerprint}).$$

<figure class="fig">
<svg viewBox="0 0 720 274" role="img" aria-label="Cuckoo filter insertion that evicts a fingerprint">
<defs><marker id="ps-a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t2" x="66" y="78" text-anchor="middle">bucket 0</text>
<rect class="box" x="30" y="88" width="72" height="26" rx="2"/>
<text class="tm" x="66" y="106" text-anchor="middle">1c</text>
<rect class="box" x="30" y="116" width="72" height="26" rx="2"/>
<rect class="box" x="30" y="144" width="72" height="26" rx="2"/>
<rect class="box" x="30" y="172" width="72" height="26" rx="2"/>
<text class="t2" x="150" y="78" text-anchor="middle">bucket 1</text>
<rect class="box" x="114" y="88" width="72" height="26" rx="2"/>
<text class="tm" x="150" y="106" text-anchor="middle">e2</text>
<rect class="box" x="114" y="116" width="72" height="26" rx="2"/>
<text class="tm" x="150" y="134" text-anchor="middle">07</text>
<rect class="box" x="114" y="144" width="72" height="26" rx="2"/>
<rect class="box" x="114" y="172" width="72" height="26" rx="2"/>
<text class="t2" x="234" y="78" text-anchor="middle">bucket 2</text>
<rect class="box" x="198" y="88" width="72" height="26" rx="2"/>
<text class="tm" x="234" y="106" text-anchor="middle">9a</text>
<rect class="box" x="198" y="116" width="72" height="26" rx="2"/>
<text class="tm" x="234" y="134" text-anchor="middle">3f</text>
<rect class="box" x="198" y="144" width="72" height="26" rx="2"/>
<text class="tm" x="234" y="162" text-anchor="middle">51</text>
<rect class="box" x="198" y="172" width="72" height="26" rx="2"/>
<text class="tm" x="234" y="190" text-anchor="middle">b8</text>
<text class="t2" x="318" y="78" text-anchor="middle">bucket 3</text>
<rect class="box" x="282" y="88" width="72" height="26" rx="2"/>
<text class="tm" x="318" y="106" text-anchor="middle">44</text>
<rect class="box" x="282" y="116" width="72" height="26" rx="2"/>
<rect class="box" x="282" y="144" width="72" height="26" rx="2"/>
<rect class="box" x="282" y="172" width="72" height="26" rx="2"/>
<text class="t2" x="402" y="78" text-anchor="middle">bucket 4</text>
<rect class="box" x="366" y="88" width="72" height="26" rx="2"/>
<text class="tm" x="402" y="106" text-anchor="middle">d0</text>
<rect class="box" x="366" y="116" width="72" height="26" rx="2"/>
<text class="tm" x="402" y="134" text-anchor="middle">6e</text>
<rect class="w2" x="366" y="144" width="72" height="26" rx="2"/>
<text class="tm" x="402" y="162" text-anchor="middle">c4</text>
<rect class="box" x="366" y="172" width="72" height="26" rx="2"/>
<text class="t2" x="486" y="78" text-anchor="middle">bucket 5</text>
<rect class="box" x="450" y="88" width="72" height="26" rx="2"/>
<text class="tm" x="486" y="106" text-anchor="middle">72</text>
<rect class="box" x="450" y="116" width="72" height="26" rx="2"/>
<text class="tm" x="486" y="134" text-anchor="middle">a5</text>
<rect class="box" x="450" y="144" width="72" height="26" rx="2"/>
<text class="tm" x="486" y="162" text-anchor="middle">18</text>
<rect class="box" x="450" y="172" width="72" height="26" rx="2"/>
<text class="t2" x="570" y="78" text-anchor="middle">bucket 6</text>
<rect class="box" x="534" y="88" width="72" height="26" rx="2"/>
<rect class="box" x="534" y="116" width="72" height="26" rx="2"/>
<rect class="box" x="534" y="144" width="72" height="26" rx="2"/>
<rect class="box" x="534" y="172" width="72" height="26" rx="2"/>
<text class="t2" x="654" y="78" text-anchor="middle">bucket 7</text>
<rect class="hot" x="618" y="88" width="72" height="26" rx="2"/>
<text class="tm" x="654" y="106" text-anchor="middle">c4 → 5d</text>
<rect class="box" x="618" y="116" width="72" height="26" rx="2"/>
<text class="tm" x="654" y="134" text-anchor="middle">2b</text>
<rect class="box" x="618" y="144" width="72" height="26" rx="2"/>
<text class="tm" x="654" y="162" text-anchor="middle">90</text>
<rect class="box" x="618" y="172" width="72" height="26" rx="2"/>
<text class="tm" x="654" y="190" text-anchor="middle">fd</text>
<rect class="hot" x="300" y="8" width="150" height="28" rx="3"/>
<text x="375" y="27" text-anchor="middle">insert x, tag 5d</text>
<path class="edge" d="M330 36L240 64" marker-end="url(#ps-a2)"/>
<path class="edge" d="M430 36L622 66" marker-end="url(#ps-a2)"/>
<text class="t2" x="228" y="40" text-anchor="end">h(x) = 2, full</text>
<text class="t2" x="570" y="40">2 ⊕ 5 = 7, full</text>
<path class="s2" d="M640 204C640 250 402 250 402 206" marker-end="url(#ps-a2)"/>
<text class="t2" x="520" y="262" text-anchor="middle">evicted tag c4 moves to 7 ⊕ 3 = 4</text>
</svg>
<figcaption>Inserting into a cuckoo filter with four-slot buckets. Both candidate buckets of x are full, so x takes a slot in bucket 7 and the tag it evicts moves to its own alternate bucket. That bucket is computed from the current index and the tag (here hash(5d) = 5 and hash(c4) = 3), so the original key is never needed.</figcaption>
</figure>

**Error.** A query compares its fingerprint with up to $2b$ stored ones, where $b$ is the bucket size. Each matches by accident with probability about $2^{-f}$, so

$$\varepsilon \lesssim \frac{2b}{2^f} \quad\Longrightarrow\quad f \approx \log_2\frac1\varepsilon + \log_2 (2b).$$

With $b = 4$ the overhead is 3 bits, and four-slot buckets fill to about 95% before insertion starts to fail. The cost is therefore $(\log_2(1/\varepsilon) + 3)/0.95$ bits per key, which beats an optimal Bloom filter once $\varepsilon$ is below about 0.35%. The paper's semi-sorted variant saves one more bit per key and moves the crossover to 3%.

**Deletion** works by removing one copy of the fingerprint from either bucket. It is safe only for keys that really were inserted. Deleting a key that was not may remove a matching fingerprint belonging to another key and create a false negative.

**Insertion can fail** near full load, and the filter must then be rebuilt larger from the original keys. A Bloom filter only degrades.

<figure class="fig">
<svg viewBox="0 0 770 316" role="img" aria-label="Bits per key against false positive rate for four filters">
<path class="grid" d="M60 270.0H560"/>
<text class="t2" x="52" y="274" text-anchor="end">0</text>
<path class="grid" d="M60 223.8H560"/>
<text class="t2" x="52" y="227.846" text-anchor="end">5</text>
<path class="grid" d="M60 177.7H560"/>
<text class="t2" x="52" y="181.692" text-anchor="end">10</text>
<path class="grid" d="M60 131.5H560"/>
<text class="t2" x="52" y="135.538" text-anchor="end">15</text>
<path class="grid" d="M60 85.4H560"/>
<text class="t2" x="52" y="89.3846" text-anchor="end">20</text>
<path class="grid" d="M60 39.2H560"/>
<text class="t2" x="52" y="43.2308" text-anchor="end">25</text>
<path class="grid" d="M60.1 30V270"/>
<text class="t2" x="60.0725" y="288" text-anchor="middle">10%</text>
<path class="grid" d="M185.1 30V270"/>
<text class="t2" x="185.051" y="288" text-anchor="middle">1%</text>
<path class="grid" d="M310.0 30V270"/>
<text class="t2" x="310.03" y="288" text-anchor="middle">0.1%</text>
<path class="grid" d="M435.0 30V270"/>
<text class="t2" x="435.008" y="288" text-anchor="middle">0.01%</text>
<path class="grid" d="M560.0 30V270"/>
<text class="t2" x="559.986" y="288" text-anchor="middle">0.001%</text>
<path class="axis" d="M60 270H560"/>
<text class="t2" x="310" y="307" text-anchor="middle">false positive rate ε</text>
<text class="t2" x="8" y="18">bits per key</text>
<path class="s1" d="M60 225.8L560 48.8"/>
<text x="567" y="53.8008">Bloom: 1.44 log₂(1/ε)</text>
<path class="s2" d="M60 208.6L560 79.5"/>
<text x="567" y="84.4575">Cuckoo: (log₂(1/ε) + 3)/0.95</text>
<path class="s3" d="M60 235.5L560 97.5"/>
<text x="567" y="102.512">Binary fuse: 1.125 log₂(1/ε)</text>
<path class="axis dash" d="M60 239.4L560 116.7"/>
<text x="567" y="121.677">Lower bound: log₂(1/ε)</text>
</svg>
<figcaption>Space against accuracy, from the formulas in the text. Bloom pays a multiplicative 44%, cuckoo a fixed 3 bits plus its load factor, so the lines cross near ε = 0.35%. Binary fuse filters are smaller but must be built once from a fixed key set.</figcaption>
</figure>

If the key set is fixed, as in an immutable file, a **static** filter is smaller. *Xor* filters store about $1.23\log_2(1/\varepsilon)$ bits per key, and *binary fuse* filters about $1.125\log_2(1/\varepsilon)$, or $1.075$ with four probes instead of three. They solve a system of equations so that the XOR of three table entries equals the key's fingerprint, and they cannot be updated afterwards.

| Choose | When |
|---|---|
| Bloom (blocked) | Keys arrive over time, no deletion, error around 1% |
| Cuckoo | Deletion is needed, or a low error rate with updates |
| Binary fuse | The full key set is known when the filter is built |
| An exact hash set | It fits in memory. Check this first |

## Count-Min sketch

To count how often each key occurs without storing the keys, keep $d$ rows of $w$ counters, with one hash function per row. An update adds 1 to one counter in each row. The estimate is the **minimum** of a key's $d$ counters.

<figure class="fig">
<svg viewBox="0 0 720 242" role="img" aria-label="Count-Min sketch with four rows of twelve counters">
<defs><marker id="ps-a3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="ti" x="182" y="52" text-anchor="end">h₁</text>
<rect class="box" x="196" y="30" width="42" height="32" rx="0"/>
<text class="tm" x="217" y="51" text-anchor="middle">43</text>
<rect class="box" x="238" y="30" width="42" height="32" rx="0"/>
<text class="tm" x="259" y="51" text-anchor="middle">56</text>
<rect class="box" x="280" y="30" width="42" height="32" rx="0"/>
<text class="tm" x="301" y="51" text-anchor="middle">52</text>
<rect class="w1" x="322" y="30" width="42" height="32" rx="0"/>
<text class="tm" x="343" y="51" text-anchor="middle">131</text>
<rect class="box" x="364" y="30" width="42" height="32" rx="0"/>
<text class="tm" x="385" y="51" text-anchor="middle">30</text>
<rect class="box" x="406" y="30" width="42" height="32" rx="0"/>
<text class="tm" x="427" y="51" text-anchor="middle">56</text>
<rect class="box" x="448" y="30" width="42" height="32" rx="0"/>
<text class="tm" x="469" y="51" text-anchor="middle">58</text>
<rect class="box" x="490" y="30" width="42" height="32" rx="0"/>
<text class="tm" x="511" y="51" text-anchor="middle">58</text>
<rect class="box" x="532" y="30" width="42" height="32" rx="0"/>
<text class="tm" x="553" y="51" text-anchor="middle">4</text>
<rect class="box" x="574" y="30" width="42" height="32" rx="0"/>
<text class="tm" x="595" y="51" text-anchor="middle">27</text>
<rect class="box" x="616" y="30" width="42" height="32" rx="0"/>
<text class="tm" x="637" y="51" text-anchor="middle">36</text>
<rect class="box" x="658" y="30" width="42" height="32" rx="0"/>
<text class="tm" x="679" y="51" text-anchor="middle">16</text>
<path class="edge" d="M92 112L160 47" marker-end="url(#ps-a3)"/>
<text class="ti" x="182" y="98" text-anchor="end">h₂</text>
<rect class="box" x="196" y="76" width="42" height="32" rx="0"/>
<text class="tm" x="217" y="97" text-anchor="middle">22</text>
<rect class="box" x="238" y="76" width="42" height="32" rx="0"/>
<text class="tm" x="259" y="97" text-anchor="middle">37</text>
<rect class="box" x="280" y="76" width="42" height="32" rx="0"/>
<text class="tm" x="301" y="97" text-anchor="middle">48</text>
<rect class="box" x="322" y="76" width="42" height="32" rx="0"/>
<text class="tm" x="343" y="97" text-anchor="middle">34</text>
<rect class="box" x="364" y="76" width="42" height="32" rx="0"/>
<text class="tm" x="385" y="97" text-anchor="middle">10</text>
<rect class="box" x="406" y="76" width="42" height="32" rx="0"/>
<text class="tm" x="427" y="97" text-anchor="middle">40</text>
<rect class="box" x="448" y="76" width="42" height="32" rx="0"/>
<text class="tm" x="469" y="97" text-anchor="middle">52</text>
<rect class="box" x="490" y="76" width="42" height="32" rx="0"/>
<text class="tm" x="511" y="97" text-anchor="middle">13</text>
<rect class="box" x="532" y="76" width="42" height="32" rx="0"/>
<text class="tm" x="553" y="97" text-anchor="middle">32</text>
<rect class="hot" x="574" y="76" width="42" height="32" rx="0"/>
<text class="tm" x="595" y="97" text-anchor="middle">118</text>
<rect class="box" x="616" y="76" width="42" height="32" rx="0"/>
<text class="tm" x="637" y="97" text-anchor="middle">20</text>
<rect class="box" x="658" y="76" width="42" height="32" rx="0"/>
<text class="tm" x="679" y="97" text-anchor="middle">54</text>
<path class="edge" d="M92 112L160 93" marker-end="url(#ps-a3)"/>
<text class="ti" x="182" y="144" text-anchor="end">h₃</text>
<rect class="box" x="196" y="122" width="42" height="32" rx="0"/>
<text class="tm" x="217" y="143" text-anchor="middle">3</text>
<rect class="box" x="238" y="122" width="42" height="32" rx="0"/>
<text class="tm" x="259" y="143" text-anchor="middle">28</text>
<rect class="box" x="280" y="122" width="42" height="32" rx="0"/>
<text class="tm" x="301" y="143" text-anchor="middle">53</text>
<rect class="box" x="322" y="122" width="42" height="32" rx="0"/>
<text class="tm" x="343" y="143" text-anchor="middle">25</text>
<rect class="box" x="364" y="122" width="42" height="32" rx="0"/>
<text class="tm" x="385" y="143" text-anchor="middle">8</text>
<rect class="box" x="406" y="122" width="42" height="32" rx="0"/>
<text class="tm" x="427" y="143" text-anchor="middle">47</text>
<rect class="w1" x="448" y="122" width="42" height="32" rx="0"/>
<text class="tm" x="469" y="143" text-anchor="middle">164</text>
<rect class="box" x="490" y="122" width="42" height="32" rx="0"/>
<text class="tm" x="511" y="143" text-anchor="middle">57</text>
<rect class="box" x="532" y="122" width="42" height="32" rx="0"/>
<text class="tm" x="553" y="143" text-anchor="middle">59</text>
<rect class="box" x="574" y="122" width="42" height="32" rx="0"/>
<text class="tm" x="595" y="143" text-anchor="middle">55</text>
<rect class="box" x="616" y="122" width="42" height="32" rx="0"/>
<text class="tm" x="637" y="143" text-anchor="middle">22</text>
<rect class="box" x="658" y="122" width="42" height="32" rx="0"/>
<text class="tm" x="679" y="143" text-anchor="middle">43</text>
<path class="edge" d="M92 112L160 139" marker-end="url(#ps-a3)"/>
<text class="ti" x="182" y="190" text-anchor="end">h₄</text>
<rect class="box" x="196" y="168" width="42" height="32" rx="0"/>
<text class="tm" x="217" y="189" text-anchor="middle">58</text>
<rect class="w1" x="238" y="168" width="42" height="32" rx="0"/>
<text class="tm" x="259" y="189" text-anchor="middle">122</text>
<rect class="box" x="280" y="168" width="42" height="32" rx="0"/>
<text class="tm" x="301" y="189" text-anchor="middle">34</text>
<rect class="box" x="322" y="168" width="42" height="32" rx="0"/>
<text class="tm" x="343" y="189" text-anchor="middle">55</text>
<rect class="box" x="364" y="168" width="42" height="32" rx="0"/>
<text class="tm" x="385" y="189" text-anchor="middle">35</text>
<rect class="box" x="406" y="168" width="42" height="32" rx="0"/>
<text class="tm" x="427" y="189" text-anchor="middle">10</text>
<rect class="box" x="448" y="168" width="42" height="32" rx="0"/>
<text class="tm" x="469" y="189" text-anchor="middle">27</text>
<rect class="box" x="490" y="168" width="42" height="32" rx="0"/>
<text class="tm" x="511" y="189" text-anchor="middle">36</text>
<rect class="box" x="532" y="168" width="42" height="32" rx="0"/>
<text class="tm" x="553" y="189" text-anchor="middle">18</text>
<rect class="box" x="574" y="168" width="42" height="32" rx="0"/>
<text class="tm" x="595" y="189" text-anchor="middle">42</text>
<rect class="box" x="616" y="168" width="42" height="32" rx="0"/>
<text class="tm" x="637" y="189" text-anchor="middle">24</text>
<rect class="box" x="658" y="168" width="42" height="32" rx="0"/>
<text class="tm" x="679" y="189" text-anchor="middle">56</text>
<path class="edge" d="M92 112L160 185" marker-end="url(#ps-a3)"/>
<rect class="w1" x="10" y="96" width="82" height="32" rx="3"/>
<text x="51" y="117" text-anchor="middle">key x</text>
<text class="t2" x="448" y="18" text-anchor="middle">w counters per row</text>
<text class="t2" x="448" y="232" text-anchor="middle">estimate of f(x) = min(131, 118, 164, 122) = 118, never below the true count</text>
</svg>
<figcaption>Count-Min with d = 4 rows and w = 12 counters. Every counter that x touches holds f(x) plus whatever else landed there, so the smallest is the least contaminated.</figcaption>
</figure>

### Deriving the bound

Let $f(x)$ be the true count and $N$ the total of all counts. In one row, the counter for $x$ holds $f(x)$ plus the counts of every key that collides with it. Each other key collides with probability $1/w$, so the expected excess is at most $N/w$. Choose $w = \lceil e/\varepsilon \rceil$. By Markov's inequality,

$$\Pr[\text{excess in one row} > \varepsilon N] \le \frac{N/w}{\varepsilon N} \le \frac1e.$$

The minimum fails only if all $d$ rows fail. The rows are independent, so the probability is at most $e^{-d}$, and $d = \lceil \ln(1/\delta) \rceil$ makes it at most $\delta$:

$$f(x) \le \hat f(x) \le f(x) + \varepsilon N \quad\text{with probability at least } 1 - \delta.$$

For $\varepsilon = 0.1\%$ and $\delta = 1\%$: $w = 2719$, $d = 5$, a total of 13,595 counters, or 54 kB at 4 bytes each, regardless of how many distinct keys appear.

### What the bound means

The error is relative to $N$, not to $f(x)$. A simulation makes this concrete: 100,000 events over 20,000 keys with a Zipf distribution, in a sketch with $w = 272$ and $d = 5$ ($\varepsilon = 1\%$).

| Key | True count | Estimate |
|---|---|---|
| Rank 1 | 9,501 | 9,594 |
| Rank 2 | 4,751 | 4,900 |
| Rank 5 | 1,861 | 2,031 |
| Average excess over all keys | | 137 |
| Largest excess | | 522 |
| Bound $\varepsilon N$ | | 999 |

The top keys are accurate to a few percent. A key that occurred ten times is reported as about 150. **Count-Min finds heavy hitters; it does not count rare items.** To list the heavy hitters, keep a small heap of the keys with the largest estimates next to the sketch.

Two refinements:

- **Conservative update** raises a counter only as far as the new estimate requires. It reduces the error noticeably, but gives up deletions and exact merging.
- **Count Sketch** multiplies each update by a random sign $\pm 1$ and takes the median of the rows. Collisions cancel on average, so the estimate is unbiased, and the error scales with $\lVert f \rVert_2$ instead of $N$. On skewed data that is much smaller, but the width must grow as $1/\varepsilon^2$.

## HyperLogLog

Counting distinct items exactly requires remembering them all. HyperLogLog remembers only how surprising the most surprising hash was.

Hash each item to a random bit string. Half of all strings start with 1, a quarter with 01, an eighth with 001. If the longest run of leading zeros seen is 9, you have probably looked at around $2^{10}$ distinct strings. Repeated items hash to the same string and change nothing, which is exactly what counting *distinct* items requires.

### From one bad estimate to a good one

A single maximum is a poor estimator: it can only be a power of two, and one lucky hash ruins it. The remedy is to average many. Use the first $p$ bits of the hash to pick one of $m = 2^p$ registers, and in each register keep the largest value of $\rho$, the position of the first 1 in the remaining bits. Each register sees about $n/m$ items, so $2^{M_j}$ is of the order of $n/m$. Combine them by a harmonic mean, which damps the occasional huge value:

$$\hat n = \alpha_m \, m^2 \left( \sum_{j=1}^{m} 2^{-M_j} \right)^{-1}, \qquad \alpha_m \approx \frac{0.7213}{1 + 1.079/m} \quad (m \ge 128).$$

The constant $\alpha_m$ corrects a systematic bias. The relative standard error is

$$\frac{\sigma}{n} \approx \frac{1.04}{\sqrt m}.$$

The $1/\sqrt m$ is ordinary averaging over $m$ nearly independent registers; the constant comes from the variance of a single register (Flajolet et al., 2007). Registers need only 6 bits, since $\rho$ is at most 64 or so: the size grows with $\log \log n$, which gives the algorithm its name.

Redis uses $m = 16{,}384$ registers of 6 bits: 12 kB, a standard error of 0.81%, and cardinalities up to $2^{64}$. Halving the error costs four times the memory.

<figure class="fig">
<svg viewBox="0 0 720 296" role="img" aria-label="Error of the raw HyperLogLog estimate and of linear counting against cardinality">
<path class="grid" d="M60 250.0H670"/>
<text class="t2" x="52" y="254" text-anchor="end">0%</text>
<path class="grid" d="M60 206.0H670"/>
<text class="t2" x="52" y="210" text-anchor="end">2%</text>
<path class="grid" d="M60 162.0H670"/>
<text class="t2" x="52" y="166" text-anchor="end">4%</text>
<path class="grid" d="M60 118.0H670"/>
<text class="t2" x="52" y="122" text-anchor="end">6%</text>
<path class="grid" d="M60 74.0H670"/>
<text class="t2" x="52" y="78" text-anchor="end">8%</text>
<path class="grid" d="M60 30.0H670"/>
<text class="t2" x="52" y="34" text-anchor="end">10%</text>
<text class="t2" x="60" y="268" text-anchor="middle">64</text>
<text class="t2" x="182" y="268" text-anchor="middle">256</text>
<text class="t2" x="304" y="268" text-anchor="middle">1,024</text>
<text class="t2" x="426" y="268" text-anchor="middle">4,096</text>
<text class="t2" x="548" y="268" text-anchor="middle">16,384</text>
<text class="t2" x="670" y="268" text-anchor="middle">65,536</text>
<path class="axis" d="M60 250H670"/>
<text class="t2" x="365" y="288" text-anchor="middle">true number of distinct items</text>
<path class="axis dash" d="M60 178.5H670"/>
<text class="t2" x="668" y="152.5" text-anchor="end">1.04/√1024 = 3.25%</text>
<path class="s1" d="M348.6 30.0L349.7 38.5L365.0 119.0L380.2 165.4L395.5 186.3L410.7 189.4L426.0 188.8L441.2 187.9L456.5 186.0L471.7 185.9L487.0 184.2L502.2 183.8L517.5 182.7L532.7 182.1L548.0 181.0L563.2 181.9L578.5 181.7L593.7 180.7L609.0 180.3L624.2 179.4L639.5 181.6L654.7 183.5L670.0 183.0"/>
<path class="s2" d="M60.0 201.7L75.1 201.7L90.0 201.4L105.2 201.0L121.0 199.8L136.1 201.4L151.5 202.0L166.6 201.7L182.0 199.6L197.1 199.6L212.5 200.4L227.6 199.8L243.0 199.2L258.1 198.0L273.5 196.9L288.7 195.7L304.0 194.8L319.2 192.7L334.5 188.7L349.7 182.4L365.0 177.0L380.2 168.0L395.5 159.4L410.7 140.2L426.0 121.3L441.2 76.2"/>
<text x="342.627" y="46" text-anchor="end">raw estimate</text>
<text class="t2" x="342.627" y="63" text-anchor="end">reaches 1,100% at 64</text>
<text x="449.232" y="80.2">linear counting</text>
<text class="t2" x="12" y="12">RMS relative error</text>
<path class="edge dash" d="M384.6 20V250"/>
<text class="t2" x="390.638" y="240">switch at 2.5m</text>
</svg>
<figcaption>Simulated error of a HyperLogLog with m = 1,024 registers (1,000 runs per point). The raw harmonic-mean formula is badly biased for small sets; linear counting on the empty registers is excellent there and degrades as they fill. The original algorithm switches at 2.5m. The small hump at the handover is what HyperLogLog++ and later estimators remove.</figcaption>
</figure>

For small $n$ most registers are still empty and the raw formula fails. Counting the empty registers $V$ works better there. This is **linear counting**, and it is the Bloom filter calculation in reverse: $V/m \approx e^{-n/m}$, so $\hat n = m \ln(m/V)$.

### Pitfalls

- **Intersections are unreliable.** Unions are exact merges (take the larger register), and $|A \cap B| = |A| + |B| - |A \cup B|$ is tempting. But the error is relative to the *union*. For two sets of a million items with 10,000 in common, a 0.81% error on a union of two million is about 16,000, larger than the answer. Use MinHash or theta sketches for intersections.
- **Use a 64-bit hash.** With 32 bits, collisions bias the count from about a hundred million items upward.
- **Newer variants are smaller.** UltraLogLog (2023) encodes the same information in 28% less space and ExaLogLog (EDBT 2025) reaches the same error in 43% less, both by keeping extra bits about values just below the maximum.

## Quantile sketches

Latency targets are stated as percentiles, and percentiles cannot be averaged: the mean of ten servers' 99th percentiles is not the 99th percentile of anything. Mergeable quantile sketches solve this. They differ in what "error" means:

- **Rank error.** You ask for the 99th percentile and get a value whose true rank lies between, say, the 98.7th and 99.3rd. In a long tail those values can be far apart.
- **Relative value error.** You get a value within, say, 1% of the true one.

### KLL: compaction with coin flips

KLL (Karnin, Lang and Liberty, 2016) is a stack of buffers. Items enter at level 0. When a buffer fills, sort it, flip a coin, and send either the odd-numbered or the even-numbered items to the next level, where each counts for twice as many originals. The rest are discarded.

<figure class="fig">
<svg viewBox="0 0 720 230" role="img" aria-label="A KLL compactor halving a sorted buffer">
<defs><marker id="ps-a4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t2" x="12" y="49">level h, weight 1</text>
<rect class="box" x="190" y="30" width="56" height="30" rx="3"/>
<text class="tm" x="218" y="50" text-anchor="middle">3</text>
<rect class="box" x="250" y="30" width="56" height="30" rx="3"/>
<text class="tm" x="278" y="50" text-anchor="middle">7</text>
<rect class="box" x="310" y="30" width="56" height="30" rx="3"/>
<text class="tm" x="338" y="50" text-anchor="middle">12</text>
<rect class="box" x="370" y="30" width="56" height="30" rx="3"/>
<text class="tm" x="398" y="50" text-anchor="middle">18</text>
<rect class="box" x="430" y="30" width="56" height="30" rx="3"/>
<text class="tm" x="458" y="50" text-anchor="middle">21</text>
<rect class="box" x="490" y="30" width="56" height="30" rx="3"/>
<text class="tm" x="518" y="50" text-anchor="middle">30</text>
<rect class="box" x="550" y="30" width="56" height="30" rx="3"/>
<text class="tm" x="578" y="50" text-anchor="middle">44</text>
<rect class="box" x="610" y="30" width="56" height="30" rx="3"/>
<text class="tm" x="638" y="50" text-anchor="middle">51</text>
<text class="t2" x="12" y="129">heads: keep 1st, 3rd, …</text>
<rect class="w1" x="190" y="110" width="56" height="30" rx="3"/>
<text class="tm" x="218" y="130" text-anchor="middle">3</text>
<rect class="w1" x="310" y="110" width="56" height="30" rx="3"/>
<text class="tm" x="338" y="130" text-anchor="middle">12</text>
<rect class="w1" x="430" y="110" width="56" height="30" rx="3"/>
<text class="tm" x="458" y="130" text-anchor="middle">21</text>
<rect class="w1" x="550" y="110" width="56" height="30" rx="3"/>
<text class="tm" x="578" y="130" text-anchor="middle">44</text>
<text class="t2" x="666" y="158" text-anchor="end">rank(12) = 2 × 2 = 4</text>
<text class="t2" x="12" y="191">tails: keep 2nd, 4th, …</text>
<rect class="w2" x="250" y="172" width="56" height="30" rx="3"/>
<text class="tm" x="278" y="192" text-anchor="middle">7</text>
<rect class="w2" x="370" y="172" width="56" height="30" rx="3"/>
<text class="tm" x="398" y="192" text-anchor="middle">18</text>
<rect class="w2" x="490" y="172" width="56" height="30" rx="3"/>
<text class="tm" x="518" y="192" text-anchor="middle">30</text>
<rect class="w2" x="610" y="172" width="56" height="30" rx="3"/>
<text class="tm" x="638" y="192" text-anchor="middle">51</text>
<text class="t2" x="666" y="220" text-anchor="end">rank(12) = 1 × 2 = 2</text>
<text class="t2" x="430" y="20" text-anchor="middle">full buffer, sorted; true rank(12) = 3</text>
<text class="t2" x="430" y="92" text-anchor="middle">survivors move to level h + 1, weight 2</text>
</svg>
<figcaption>One compaction. For any query value the rank after compaction is either exactly right or off by one old weight, up or down with equal probability. The errors have mean zero, so over many compactions they add like a random walk rather than linearly.</figcaption>
</figure>

**Why the error is small.** A compaction at level $h$ changes the rank of a query value by $0$ or $\pm 2^h$ with mean zero. Different compactions use independent coins, so *variances* add, not errors. Let the top buffer hold $k$ items and let capacities shrink by a factor $c$, with $1/2 < c < 1$, at each level below it. The number of compactions at level $h$ is about $n/(2^h k_h)$, and with top level $H$, where $2^H \approx n/k$:

$$\operatorname{Var} \lesssim \sum_{h \le H} \frac{n}{2^h k_h}\, 4^h = \frac{n\,2^H}{k} \sum_{i \ge 0} \left(\frac{1}{2c}\right)^{i} = O\!\left(\frac{n^2}{k^2}\right).$$

So the rank error is a constant times $n/k$, while the buffers hold only $k(1 + c + c^2 + \cdots) = k/(1-c)$ items. The low levels compact constantly but their errors are tiny, which is why they can be small. The size is nearly independent of $n$, and the guarantee holds for any input order or distribution. The default in Apache DataSketches, $k = 200$, has a rank error of 1.33% at 99% confidence.

### t-digest: accuracy at the tails

A t-digest (Dunning) summarises the data by clusters, each a mean and a weight, and lets clusters near the median be large while forcing those near the ends to be small. A **scale function** sets the limit, for example

$$k(q) = \frac{\delta}{2\pi} \arcsin(2q - 1),$$

where a cluster may span at most one unit of $k$. The slope of $k$ gives the width: a cluster near quantile $q$ covers a fraction of about $(2\pi/\delta)\sqrt{q(1-q)}$ of the data. With $\delta = 100$ that is 3.1% at the median and 0.6% at the 99th percentile, and the last cluster holds at most about 0.1%.

This suits latency monitoring and works well in practice, but there is no worst-case guarantee, and inputs are known on which the error is large.

| Need | Sketch |
|---|---|
| Proven rank error on any data | KLL |
| Extreme percentiles of well-behaved data | t-digest |
| A value within 1% of the true value, even at the tails | DDSketch |

DDSketch (2019) is the simplest: a histogram with logarithmic buckets $(\gamma^{i-1}, \gamma^i]$ and $\gamma = (1+\alpha)/(1-\alpha)$, which guarantees relative value error $\alpha$. It is deterministic. The price is that the number of buckets grows with the logarithm of the data's range.

## MinHash and locality-sensitive hashing

How similar are two documents, each viewed as a set of words or short phrases? The **Jaccard similarity** is $J(A,B) = |A \cap B| / |A \cup B|$.

Hash every element and keep the smallest hash in each set. The smallest hash over $A \cup B$ belongs to each element of the union with equal probability. The two minima agree exactly when that element lies in both sets, so

$$\Pr[\min h(A) = \min h(B)] = \frac{|A \cap B|}{|A \cup B|} = J(A,B).$$

Repeat with $k$ hash functions and count the fraction that agree. This averages $k$ coin flips with success probability $J$, so the standard error is $\sqrt{J(1-J)/k} \le 1/(2\sqrt k)$. With $k = 128$ it is at most 4.4 percentage points.

```python
import hashlib

def signature(items, k=128):
    def h(seed, x):
        d = hashlib.blake2b(x.encode(), digest_size=8, salt=seed.to_bytes(8, "little"))
        return int.from_bytes(d.digest(), "little")
    return [min(h(s, x) for x in items) for s in range(k)]

def similarity(a, b):
    return sum(x == y for x, y in zip(a, b)) / len(a)
```

This version evaluates $k$ hashes per element. *One-permutation* MinHash gets a similar signature from a single hash by splitting its range into $k$ bins.

### Finding similar pairs without comparing all pairs

Among a million documents there are $5 \times 10^{11}$ pairs, too many to compare even with short signatures. **Locality-sensitive hashing** makes similar items collide on purpose. Cut each signature into $b$ bands of $r$ rows and put two documents in the same bucket if any whole band agrees. For similarity $s$, one band agrees with probability $s^r$, so

$$\Pr[\text{candidate}] = 1 - (1 - s^r)^b.$$

<figure class="fig">
<svg viewBox="0 0 720 286" role="img" aria-label="Three S-shaped candidate probability curves">
<path class="grid" d="M60 240.0H620"/>
<text class="t2" x="52" y="244" text-anchor="end">0</text>
<text class="t2" x="60" y="258" text-anchor="middle">0</text>
<path class="grid" d="M60 198.0H620"/>
<text class="t2" x="52" y="202" text-anchor="end">0.2</text>
<text class="t2" x="172" y="258" text-anchor="middle">0.2</text>
<path class="grid" d="M60 156.0H620"/>
<text class="t2" x="52" y="160" text-anchor="end">0.4</text>
<text class="t2" x="284" y="258" text-anchor="middle">0.4</text>
<path class="grid" d="M60 114.0H620"/>
<text class="t2" x="52" y="118" text-anchor="end">0.6</text>
<text class="t2" x="396" y="258" text-anchor="middle">0.6</text>
<path class="grid" d="M60 72.0H620"/>
<text class="t2" x="52" y="76" text-anchor="end">0.8</text>
<text class="t2" x="508" y="258" text-anchor="middle">0.8</text>
<path class="grid" d="M60 30.0H620"/>
<text class="t2" x="52" y="34" text-anchor="end">1</text>
<text class="t2" x="620" y="258" text-anchor="middle">1</text>
<path class="axis" d="M60 240H620"/>
<text class="t2" x="340" y="278" text-anchor="middle">Jaccard similarity s</text>
<text class="t2" x="8" y="16">probability of becoming a candidate pair</text>
<path class="s1" d="M60.0 240.0L69.3 237.1L78.7 228.6L88.0 215.3L97.3 198.1L106.7 178.2L116.0 157.1L125.3 135.8L134.7 115.6L144.0 97.3L153.3 81.3L162.7 68.0L172.0 57.3L181.3 49.0L190.7 42.8L200.0 38.3L209.3 35.3L218.7 33.2L228.0 31.9L237.3 31.1L246.7 30.6L256.0 30.3L265.3 30.2L274.7 30.1L284.0 30.0L293.3 30.0L302.7 30.0L312.0 30.0L321.3 30.0L330.7 30.0L340.0 30.0L349.3 30.0L358.7 30.0L368.0 30.0L377.3 30.0L386.7 30.0L396.0 30.0L405.3 30.0L414.7 30.0L424.0 30.0L433.3 30.0L442.7 30.0L452.0 30.0L461.3 30.0L470.7 30.0L480.0 30.0L489.3 30.0L498.7 30.0L508.0 30.0L517.3 30.0L526.7 30.0L536.0 30.0L545.3 30.0L554.7 30.0L564.0 30.0L573.3 30.0L582.7 30.0L592.0 30.0L601.3 30.0L610.7 30.0L620.0 30.0"/>
<text x="146.526" y="113.8">r = 2, b = 50</text>
<path class="s2" d="M60.0 240.0L69.3 240.0L78.7 240.0L88.0 240.0L97.3 240.0L106.7 240.0L116.0 240.0L125.3 239.9L134.7 239.8L144.0 239.7L153.3 239.5L162.7 239.1L172.0 238.7L181.3 238.0L190.7 237.1L200.0 235.9L209.3 234.4L218.7 232.5L228.0 230.0L237.3 227.0L246.7 223.4L256.0 219.0L265.3 213.8L274.7 207.8L284.0 200.9L293.3 193.1L302.7 184.3L312.0 174.7L321.3 164.2L330.7 153.0L340.0 141.3L349.3 129.2L358.7 116.9L368.0 104.8L377.3 93.0L386.7 81.9L396.0 71.6L405.3 62.4L414.7 54.5L424.0 47.8L433.3 42.5L442.7 38.3L452.0 35.3L461.3 33.2L470.7 31.8L480.0 30.9L489.3 30.4L498.7 30.2L508.0 30.1L517.3 30.0L526.7 30.0L536.0 30.0L545.3 30.0L554.7 30.0L564.0 30.0L573.3 30.0L582.7 30.0L592.0 30.0L601.3 30.0L610.7 30.0L620.0 30.0"/>
<text x="345.696" y="149.5">r = 5, b = 20</text>
<path class="s3" d="M60.0 240.0L69.3 240.0L78.7 240.0L88.0 240.0L97.3 240.0L106.7 240.0L116.0 240.0L125.3 240.0L134.7 240.0L144.0 240.0L153.3 240.0L162.7 240.0L172.0 240.0L181.3 240.0L190.7 240.0L200.0 240.0L209.3 240.0L218.7 240.0L228.0 240.0L237.3 240.0L246.7 240.0L256.0 239.9L265.3 239.9L274.7 239.9L284.0 239.8L293.3 239.7L302.7 239.5L312.0 239.3L321.3 239.0L330.7 238.5L340.0 238.0L349.3 237.2L358.7 236.1L368.0 234.7L377.3 232.9L386.7 230.6L396.0 227.6L405.3 223.9L414.7 219.2L424.0 213.4L433.3 206.3L442.7 197.8L452.0 187.7L461.3 175.9L470.7 162.5L480.0 147.6L489.3 131.5L498.7 114.5L508.0 97.4L517.3 81.0L526.7 66.1L536.0 53.4L545.3 43.7L554.7 36.9L564.0 32.9L573.3 30.9L582.7 30.2L592.0 30.0L601.3 30.0L610.7 30.0L620.0 30.0"/>
<text x="466.311" y="185.2">r = 10, b = 10</text>
</svg>
<figcaption>The same 100-value MinHash signature cut three ways. More rows per band moves the threshold to the right: about 0.14, 0.55 and 0.79 here. Compare the straight line you would get from one row and one band.</figcaption>
</figure>

With 20 bands of 5, a pair at 80% similarity is found with probability 99.96%, and one at 30% becomes a candidate 4.7% of the time. Candidates are then checked against the full signatures or the original sets, so false positives cost time and only false negatives cost accuracy. The curve rises most steeply near $s = (1/b)^{1/r}$. Choose $r$ and $b$ so that this threshold sits a little below the similarity you care about.

The same scheme works for any similarity with a suitable hash family. For the angle $\theta$ between vectors, the sign of a random projection agrees with probability $1 - \theta/\pi$ (SimHash).

## Skip lists

A skip list is a sorted linked list with express lanes, and the randomness affects only its speed. Each key joins level 0, and is promoted to each next level with probability $p$. There is no rebalancing: the coin flips keep the structure balanced in expectation, whatever the insertion order.

<figure class="fig">
<svg viewBox="0 0 728 190" role="img" aria-label="Skip list with a search path">
<defs><marker id="ps-a5" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<path class="edge" d="M62 148H98" marker-end="url(#ps-a5)"/>
<path class="edge" d="M142 148H168" marker-end="url(#ps-a5)"/>
<path class="edge" d="M212 148H238" marker-end="url(#ps-a5)"/>
<path class="edge" d="M282 148H308" marker-end="url(#ps-a5)"/>
<path class="edge" d="M352 148H378" marker-end="url(#ps-a5)"/>
<path class="edge" d="M422 148H448" marker-end="url(#ps-a5)"/>
<path class="sa" d="M492 148H518" marker-end="url(#ps-a5)"/>
<path class="edge" d="M562 148H588" marker-end="url(#ps-a5)"/>
<path class="edge" d="M632 148H666" marker-end="url(#ps-a5)"/>
<path class="edge" d="M62 106H168" marker-end="url(#ps-a5)"/>
<path class="edge" d="M212 106H308" marker-end="url(#ps-a5)"/>
<path class="edge" d="M352 106H448" marker-end="url(#ps-a5)"/>
<path class="edge" d="M492 106H518" marker-end="url(#ps-a5)"/>
<path class="edge" d="M562 106H666" marker-end="url(#ps-a5)"/>
<path class="sa" d="M62 64H168" marker-end="url(#ps-a5)"/>
<path class="sa" d="M212 64H448" marker-end="url(#ps-a5)"/>
<path class="edge" d="M492 64H666" marker-end="url(#ps-a5)"/>
<path class="edge" d="M62 22H666" marker-end="url(#ps-a5)"/>
<rect class="box" x="20" y="134" width="42" height="28" rx="2"/>
<rect class="box" x="20" y="92" width="42" height="28" rx="2"/>
<rect class="hot" x="20" y="50" width="42" height="28" rx="2"/>
<rect class="hot" x="20" y="8" width="42" height="28" rx="2"/>
<text class="tm" x="41" y="182" text-anchor="middle">head</text>
<rect class="box" x="100" y="134" width="42" height="28" rx="2"/>
<text class="tm" x="121" y="182" text-anchor="middle">3</text>
<rect class="box" x="170" y="134" width="42" height="28" rx="2"/>
<rect class="box" x="170" y="92" width="42" height="28" rx="2"/>
<rect class="hot" x="170" y="50" width="42" height="28" rx="2"/>
<text class="tm" x="191" y="182" text-anchor="middle">7</text>
<rect class="box" x="240" y="134" width="42" height="28" rx="2"/>
<text class="tm" x="261" y="182" text-anchor="middle">12</text>
<rect class="box" x="310" y="134" width="42" height="28" rx="2"/>
<rect class="box" x="310" y="92" width="42" height="28" rx="2"/>
<text class="tm" x="331" y="182" text-anchor="middle">19</text>
<rect class="box" x="380" y="134" width="42" height="28" rx="2"/>
<text class="tm" x="401" y="182" text-anchor="middle">25</text>
<rect class="hot" x="450" y="134" width="42" height="28" rx="2"/>
<rect class="hot" x="450" y="92" width="42" height="28" rx="2"/>
<rect class="hot" x="450" y="50" width="42" height="28" rx="2"/>
<text class="tm" x="471" y="182" text-anchor="middle">31</text>
<rect class="hot" x="520" y="134" width="42" height="28" rx="2"/>
<rect class="box" x="520" y="92" width="42" height="28" rx="2"/>
<text class="tm" x="541" y="182" text-anchor="middle">38</text>
<rect class="box" x="590" y="134" width="42" height="28" rx="2"/>
<text class="tm" x="611" y="182" text-anchor="middle">46</text>
<rect class="box" x="668" y="134" width="42" height="28" rx="2"/>
<rect class="box" x="668" y="92" width="42" height="28" rx="2"/>
<rect class="box" x="668" y="50" width="42" height="28" rx="2"/>
<rect class="box" x="668" y="8" width="42" height="28" rx="2"/>
<text class="tm" x="689" y="182" text-anchor="middle">end</text>
<text class="t2" x="41" y="153" text-anchor="middle">L0</text>
<text class="t2" x="41" y="111" text-anchor="middle">L1</text>
<text class="t2" x="41" y="69" text-anchor="middle">L2</text>
<text class="t2" x="41" y="27" text-anchor="middle">L3</text>
</svg>
<figcaption>Searching for 38. Move right while the next key is smaller than the target, otherwise drop a level. Highlighted boxes are where the search stood; the upper levels skip most of the bottom list.</figcaption>
</figure>

**Search cost.** Follow the search path backwards from the target. At each node, either it was promoted, with probability $p$, and the path goes up, or it was not, and the path goes left. The expected number of steps to climb one level is therefore $1/p$. With $n$ keys about $\log_{1/p} n$ levels are populated, so the expected cost is about

$$\frac{\log_{1/p} n}{p} \quad\text{steps, with}\quad 1 + p + p^2 + \cdots = \frac{1}{1-p} \quad\text{pointers per key.}$$

For a million keys, $p = 1/2$ gives about 40 steps and 2 pointers per key. Setting $p = 1/4$ also gives about 40 steps, but only 1.33 pointers, which is why Redis sorted sets use it.

Balanced trees have the same asymptotic cost and B-trees have far better cache behaviour (see [Core Data Structures](data-structures.html)). Skip lists are chosen for simplicity, for fast range scans along level 0, and above all for **concurrency**. An insertion changes a few pointers locally and never rotates a subtree, so lock-free versions are practical. Java's `ConcurrentSkipListMap` and the in-memory tables of many LSM engines are examples.

## Reservoir sampling

Choose $k$ items uniformly from a stream whose length is not known until it ends. Keep the first $k$. When item $i > k$ arrives, keep it with probability $k/i$, in place of a random resident.

```python
import random

def reservoir(stream, k):
    sample = []
    for i, x in enumerate(stream):      # i counts from 0
        if i < k:
            sample.append(x)
        else:
            j = random.randrange(i + 1)
            if j < k:
                sample[j] = x
    return sample
```

**Why it is uniform.** Item $i > k$ enters with probability $k/i$. At each later step $t$, it is evicted with probability $\frac kt \cdot \frac1k = \frac1t$, so it survives with probability $\frac{t-1}{t}$. The product telescopes:

$$\frac ki \cdot \frac{i}{i+1} \cdot \frac{i+1}{i+2} \cdots \frac{n-1}{n} = \frac kn.$$

The first $k$ items start with probability 1 and face the same product from step $k+1$, which also gives $k/n$. The sample is uniform at every moment, not only at the end.

Three extensions cover most needs:

- **Skipping.** Only about $k \ln(n/k)$ items ever enter after the first $k$. Algorithm L (Li, 1994) draws how many items to skip instead of flipping a coin for each one.
- **Weights.** Give each item the key $u^{1/w}$, with $u$ uniform on $(0,1)$ and $w$ its weight, and keep the $k$ largest keys (Efraimidis and Spirakis, 2006). This matches drawing items one at a time without replacement, with probability proportional to weight.
- **Merging.** Tag each item with a random number and keep the $k$ smallest tags. To merge reservoirs from many machines, keep the $k$ smallest tags overall.

If the tag is a *hash of the item* rather than a fresh random number, duplicates collapse and the result is a uniform sample of the **distinct** items. The $k$-th smallest tag then also estimates how many distinct items there are, because $k$ uniform values below $t$ suggest about $k/t$ in total. Sampling, distinct counting and MinHash turn out to be one idea.

## See also

- [Core Data Structures](data-structures.html): the exact hash tables and trees these replace.
- [Algorithm Design Techniques](design-techniques.html): Las Vegas and Monte Carlo algorithms, and how to amplify success.
- [Probability & Statistics](../math/probability-and-statistics.html): expectation, variance and concentration bounds.
- [Storage Internals](../technology/database-design/storage-internals.html): filters and skip lists inside a storage engine.
