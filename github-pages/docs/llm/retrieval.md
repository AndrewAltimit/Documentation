---
layout: docs
title: "LLMs: Retrieval & RAG"
description: "Finding the right passages for a language model: chunking, keyword and vector search, rerankers, vector indexes, evaluation, and when not to build any of it."
permalink: /docs/llm/retrieval.html
---

Retrieval-augmented generation (RAG) means searching a collection for passages relevant to a question and putting them in the prompt, so that the model answers from them and not from memory. It gives a model private or recent information, and it lets the reader check the source. Most of the quality is decided by the search: if the right passage is not among those retrieved, no prompt can recover it. This page is about making that search good, measuring it, and recognising when a simpler method would do.

## Do you need it?

| Situation | Use |
|---|---|
| All the material fits comfortably in the context and changes rarely | Put it in the prompt and [cache it](context-engineering.html#layout-for-caching) |
| Code, logs, or files with a meaningful structure | An [agent](agents.html) with text search and file reading |
| Facts in tables: totals, counts, "customers who..." | A database query, possibly written by the model |
| Large or changing collection of prose, many users, low latency, access rules | A retrieval index, as described below |

Size is the first question. Anthropic's advice in 2024 was to skip retrieval for collections [under about 200,000 tokens](https://www.anthropic.com/news/contextual-retrieval), roughly 500 pages. Larger windows have raised what is possible, and cost and [long-context accuracy](context-engineering.html#long-context) keep the advice from stretching indefinitely. At 2 dollars per million input tokens, 200,000 tokens cost 40 cents per question, or 2 cents when read from cache at a twentieth of the price. Twenty retrieved passages of 400 tokens cost 1.6 cents. A small, busy collection can therefore live in the prompt at almost no premium; a rarely asked one cannot.

## The pipeline

```mermaid
flowchart LR
  D[Documents] --> C[Chunk and<br/>add context]
  C --> K[(Keyword index)]
  C --> V[(Vector index)]
  Q[Question] --> K
  Q --> V
  K -->|top 50| F[Fuse]
  V -->|top 50| F
  F -->|top 50| R[Rerank]
  R -->|top 5 to 20| M[Model answers<br/>with citations]
```

Each stage looks at fewer candidates with a more expensive method. Early stages must not lose the right passage (recall); later ones must put it near the top (precision).

## Chunking

A chunk is the unit that is searched and returned. Small chunks match precisely and may lack the context to be understood. Large ones carry context, but one vector then has to stand for several topics. Between 200 and 800 tokens is a sensible place to start. Where you cut matters more than the exact length.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 258" role="img" aria-label="The same policy text cut by length on the left and by section with a heading path on the right">
<defs><marker id="rt-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text x="20" y="24" class="th">Fixed-size chunks</text>
<text x="380" y="24" class="th">Structure-aware chunks with context</text>
<text x="36" y="64" class="th">## Refunds</text>
<text x="36" y="94">Annual plans can be refunded</text>
<text x="36" y="124">within 30 days of purchase.</text>
<text x="36" y="154" class="th">## Exceptions</text>
<text x="36" y="184">This does not apply to plans</text>
<text x="36" y="214">bought through a reseller.</text>
<rect class="s2" x="24" y="44" width="270" height="56" rx="5"/>
<rect class="s2" x="24" y="104" width="270" height="56" rx="5"/>
<rect class="s2" x="24" y="164" width="270" height="56" rx="5"/>
<text x="302" y="76" class="t2">1</text>
<text x="302" y="136" class="t2">2</text>
<text x="302" y="196" class="t2">3</text>
<text x="24" y="244" class="t2">Chunk 3: what does not apply?</text>
<rect class="w1" x="384.0" y="44.0" width="312.0" height="84.0" rx="5"/>
<text x="396" y="64" class="t2">Billing policy &gt; Refunds</text>
<text x="396" y="88">Annual plans can be refunded</text>
<text x="396" y="112">within 30 days of purchase.</text>
<rect class="w1" x="384.0" y="136.0" width="312.0" height="84.0" rx="5"/>
<text x="396" y="156" class="t2">Billing policy &gt; Refunds &gt; Exceptions</text>
<text x="396" y="180">This does not apply to plans</text>
<text x="396" y="204">bought through a reseller.</text>
<text x="384" y="244" class="t2">The heading path says what &quot;this&quot; is.</text>
</svg>
<figcaption>The question &quot;can I refund a plan from a reseller?&quot; matches chunk 3 on the left, but nothing in that chunk mentions refunds, so neither the search nor the model can tell what it means.</figcaption>
</figure>

- **Cut at structure**: headings, paragraphs, functions, table rows with their header repeated. Split by length only within a section that is too long.
- **Give each chunk its context.** Prepending the title and heading path is free. Asking a model to write a sentence or two that situates each chunk costs more and helps more: in [Anthropic's tests](https://www.anthropic.com/news/contextual-retrieval) this cut the share of relevant passages missing from the top 20 from 5.7% to 3.7% with embeddings alone, and to 2.9% with keyword search added.
- **Search small, return large.** Index paragraphs, but give the model the whole section around a hit.
- **Overlap** of 10 to 20% protects against bad cuts. It is a patch for length-based splitting and unnecessary with good boundaries.

Parsing comes before all of this. A PDF table flattened into a line of numbers, or a page footer in the middle of a sentence, cannot be repaired downstream. Read fifty random chunks before tuning anything.

## Keyword search: BM25

BM25 scores a document $D$ for query terms $t$ by how rare each term is and how often it occurs:

$$
\text{score}(D) = \sum_{t} \ln\!\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right) \cdot \frac{f_t\,(k_1 + 1)}{f_t + k_1\left(1 - b + b\,\frac{\lvert D\rvert}{\text{avgdl}}\right)}
$$

Here $N$ is the number of documents, $n_t$ the number containing the term, $f_t$ the count of the term in $D$, $\lvert D\rvert$ the length of $D$ and avgdl the average length. Typical settings are $k_1 = 1.2$ and $b = 0.75$.

With $N = 1000$, a term found in 10 documents has weight $\ln(1 + 990.5/10.5) = 4.56$ and one found in 500 has weight $0.69$. A single rare word outweighs six common ones. Repetition saturates: in a document of average length the second factor is 1 for one occurrence, 1.375 for two, and never exceeds 2.2.

It needs no training or GPU, and it is exact about names, part numbers, error codes and rare words. It fails when the question and the answer use different words.

## Vector search

An embedding model maps text to a vector so that texts with similar meaning point in similar directions. Documents are embedded once; the question is embedded at query time and compared by cosine similarity. "How do I get my money back?" now finds the paragraph titled "Refunds".

What to know before choosing a model:

- **Similar is not the same as relevant.** Embeddings place "supported in version 3" and "not supported in version 3" close together, and they blur numbers and identifiers.
- **Queries and documents differ in form.** Many models expect a different prefix or mode for each. Omitting it lowers quality without raising an error.
- **One vector has limited capacity.** For any fixed dimension there are combinations of documents that [no query vector can return together](https://arxiv.org/abs/2508.21038). Queries that combine arbitrary attributes ("suppliers who are Danish and sell valves") belong in filters or keyword search.
- **Many models can be shortened.** Models trained for it keep most of their quality when vectors are cut to the first 256 or 512 dimensions.
- **Changing the model means embedding everything again.** Store the model name with the index. Vectors from two models are not comparable.

Public leaderboards such as [MTEB](https://huggingface.co/spaces/mteb/leaderboard) make a shortlist. Your own fifty questions make the decision.

## Combining them

The two methods fail on different questions, so run both and merge. Their scores are on unrelated scales. *Reciprocal rank fusion* ignores scores and uses ranks:

$$
\text{RRF}(d) = \sum_{\text{lists}} \frac{1}{60 + \text{rank}(d)}
$$

A document ranked 1st by keywords and 40th by vectors scores $1/61 + 1/100 = 0.0264$. One ranked 5th and 6th scores $1/65 + 1/66 = 0.0305$ and wins: agreement between methods counts for more than one enthusiastic vote.

```python
import math
import re
from collections import Counter, defaultdict


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        counts = [Counter(tokens(d)) for d in docs]
        size = [sum(c.values()) for c in counts]
        mean = sum(size) / len(size)
        self.postings = defaultdict(list)  # term -> [(doc, weight)]
        for i, c in enumerate(counts):
            for term, tf in c.items():
                norm = k1 * (1 - b + b * size[i] / mean)
                self.postings[term].append((i, tf * (k1 + 1) / (tf + norm)))
        self.idf = {
            t: math.log(1 + (len(docs) - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in self.postings.items()
        }

    def search(self, query, k=50):
        score = Counter()
        for term in tokens(query):
            for i, weight in self.postings.get(term, ()):
                score[i] += self.idf[term] * weight
        return [i for i, _ in score.most_common(k)]


def rrf(*rankings, k=60):
    """Fuse ranked lists of document ids, best first."""
    score = Counter()
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            score[doc] += 1 / (k + rank)
    return [doc for doc, _ in score.most_common()]
```

<figure class="fig fig--wide">
<svg viewBox="0 0 720 335" role="img" aria-label="nDCG at 10 for keyword, embedding, fused and reranked search on two public test collections">
<text x="190" y="30" class="th">SciFact: scientific claims, 300 queries, 5,183 abstracts</text>
<text x="180" y="61" text-anchor="end">BM25</text>
<rect class="w1" x="190.0" y="44.0" width="380.3" height="24.0" rx="3"/>
<text x="578.3" y="61" class="th">0.679</text>
<text x="180" y="93" text-anchor="end">Embeddings</text>
<rect class="w2" x="190.0" y="76.0" width="399.1" height="24.0" rx="3"/>
<text x="597.1" y="93" class="th">0.713</text>
<text x="180" y="125" text-anchor="end">Fused (RRF)</text>
<rect class="w3" x="190.0" y="108.0" width="405.5" height="24.0" rx="3"/>
<text x="603.5" y="125" class="th">0.724</text>
<text x="180" y="157" text-anchor="end">Fused, reranked</text>
<rect class="w4" x="190.0" y="140.0" width="390.0" height="24.0" rx="3"/>
<text x="588" y="157" class="th">0.697</text>
<text x="190" y="200" class="th">NFCorpus: lay health questions, 323 queries, 3,633 documents</text>
<text x="180" y="231" text-anchor="end">BM25</text>
<rect class="w1" x="190.0" y="214.0" width="178.5" height="24.0" rx="3"/>
<text x="376.5" y="231" class="th">0.319</text>
<text x="180" y="263" text-anchor="end">Embeddings</text>
<rect class="w2" x="190.0" y="246.0" width="192.3" height="24.0" rx="3"/>
<text x="390.3" y="263" class="th">0.343</text>
<text x="180" y="295" text-anchor="end">Fused (RRF)</text>
<rect class="w3" x="190.0" y="278.0" width="198.3" height="24.0" rx="3"/>
<text x="396.3" y="295" class="th">0.354</text>
<text x="180" y="327" text-anchor="end">Fused, reranked</text>
<rect class="w4" x="190.0" y="310.0" width="199.6" height="24.0" rx="3"/>
<text x="397.6" y="327" class="th">0.356</text>
</svg>
<figcaption>nDCG@10 (higher is better, 1 is a perfect order), measured for this page on two <a href="https://arxiv.org/abs/2104.08663">BEIR</a> collections. Embeddings: bge-small-en-v1.5. Reranker: ms-marco-MiniLM-L6-v2 on the top 50. All small models that run on a laptop.</figcaption>
</figure>

On SciFact, keyword search placed a relevant abstract in the top ten for 14 questions where embeddings did not, and embeddings did so for 20 where keywords did not. That is what fusion collects. The gain is modest, and with 300 questions a difference of 0.01 is close to noise. The mix pays most on collections with many identifiers, which neither of these has.

The last bar of each group is a warning. The reranker made no useful difference on NFCorpus and made SciFact *worse*. It was trained on web search questions, and SciFact queries are statements such as "ALDH1 expression is associated with better breast cancer outcomes". A component that improves someone else's benchmark can lower yours.

## Reranking

Embedding search compresses each document before the question is known. A **cross-encoder** reads the question and one passage together and outputs a relevance score, so it can notice that the passage is about version 2 and the question about version 3. It is far too slow for a whole collection and cheap enough for 50 candidates. **Late interaction** models such as [ColBERT](https://arxiv.org/abs/2004.12832) sit in between: they keep one vector per token and match them at query time, trading storage for precision.

A reranker can only reorder what it is given. If the right passage is at rank 200, raise the number of candidates or fix the first stage. In the Anthropic tests above, reranking the top 150 brought the miss rate from 2.9% to 1.9%. It adds latency to every query, and as the figure above shows, the gain is not guaranteed, so measure it on your data.

## Vector indexes

Comparing a query with every vector is exact and simple. One million 128-dimensional vectors took 38 ms on one CPU thread in the measurement below, and several threads or a GPU divide that. Up to a few hundred thousand vectors, exact search is often the right answer. Beyond that, an approximate nearest-neighbour (ANN) index looks at a small part of the data and accepts a small chance of missing a true neighbour. That chance is measured as *recall@k*: the share of the true top $k$ that was returned.

### HNSW: follow links

[HNSW](https://arxiv.org/abs/1603.09320) links every vector to some of its neighbours. A search starts at an entry point and repeatedly moves to the linked vector closest to the query, keeping the best `ef` candidates found so far. A few vectors also appear in sparse upper layers, which act as motorways for the first long jumps.

{% include lab.html id="vector-search" title="Greedy search through a neighbour graph" caption="With two links per point and a beam of 5, this search stops in the wrong place after 28 comparisons and finds one of the true five. Widen the beam to 16, or give each point one more link. Tap anywhere to move the query. Then switch to nearest-only links: clusters lose touch with each other and even a wide beam cannot cross the gap." %}

Two lessons carry over to real indexes. A narrow beam gets stuck at local optima, and `ef` is the setting that trades time for recall at query time. And the links matter as much as the search: HNSW skips a neighbour that is closer to an already chosen neighbour than to the point itself, which leaves room for links that lead out of a cluster. Two dimensions flatter the method. Real embeddings need more links ($M$ of 16 to 64), and the fraction of data visited falls as the collection grows.

### IVF and product quantisation: search less, store less

**IVF** clusters the vectors into cells and searches only the `nprobe` cells whose centres are nearest to the query. **Product quantisation** (PQ) splits each vector into pieces and replaces each piece with the number of the closest entry in a learned table of 256, so that a 128-dimensional vector of 512 bytes becomes 16 bytes. Distances to codes are approximate; the usual remedy is to fetch more candidates than needed and rescore them with the full vectors.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 355" role="img" aria-label="Query time against recall for four vector indexes on one million vectors, with an exact scan for comparison">
<path class="grid" d="M66 276.3H540"/>
<text x="58" y="280.3" class="t2" text-anchor="end">0.1</text>
<path class="grid" d="M66 197.5H540"/>
<text x="58" y="201.5" class="t2" text-anchor="end">1</text>
<path class="grid" d="M66 118.8H540"/>
<text x="58" y="122.8" class="t2" text-anchor="end">10</text>
<path class="grid" d="M66 40.0H540"/>
<text x="58" y="44" class="t2" text-anchor="end">100</text>
<path class="axis" d="M66.0 300v5"/>
<text x="66" y="320" class="t2" text-anchor="middle">40%</text>
<path class="axis" d="M145.0 300v5"/>
<text x="145" y="320" class="t2" text-anchor="middle">50%</text>
<path class="axis" d="M224.0 300v5"/>
<text x="224" y="320" class="t2" text-anchor="middle">60%</text>
<path class="axis" d="M303.0 300v5"/>
<text x="303" y="320" class="t2" text-anchor="middle">70%</text>
<path class="axis" d="M382.0 300v5"/>
<text x="382" y="320" class="t2" text-anchor="middle">80%</text>
<path class="axis" d="M461.0 300v5"/>
<text x="461" y="320" class="t2" text-anchor="middle">90%</text>
<path class="axis" d="M540.0 300v5"/>
<text x="540" y="320" class="t2" text-anchor="middle">100%</text>
<path class="axis" d="M66 300H540"/>
<text x="303" y="342" class="t2" text-anchor="middle">recall@10</text>
<text x="24" y="26" class="t2">milliseconds per query, one thread (log scale)</text>
<path class="s1" d="M303.4 283.1L376.2 271.8L428.8 257.3L480.6 246.1L511.1 229.8L526.6 220.2L535.1 205.4L537.8 192.0L539.0 179.8"/>
<circle class="f1" cx="303.4" cy="283.1" r="3.5"/>
<circle class="f1" cx="376.2" cy="271.8" r="3.5"/>
<circle class="f1" cx="428.8" cy="257.3" r="3.5"/>
<circle class="f1" cx="480.6" cy="246.1" r="3.5"/>
<circle class="f1" cx="511.1" cy="229.8" r="3.5"/>
<circle class="f1" cx="526.6" cy="220.2" r="3.5"/>
<circle class="f1" cx="535.1" cy="205.4" r="3.5"/>
<circle class="f1" cx="537.8" cy="192.0" r="3.5"/>
<circle class="f1" cx="539.0" cy="179.8" r="3.5"/>
<text x="442.8" y="279.3" class="th" text-anchor="start">HNSW</text>
<path class="s2" d="M165.9 276.6L293.8 260.4L402.6 237.3L478.0 215.2L519.9 194.0L535.3 170.1L538.8 149.2"/>
<circle class="f2" cx="165.9" cy="276.6" r="3.5"/>
<circle class="f2" cx="293.8" cy="260.4" r="3.5"/>
<circle class="f2" cx="402.6" cy="237.3" r="3.5"/>
<circle class="f2" cx="478.0" cy="215.2" r="3.5"/>
<circle class="f2" cx="519.9" cy="194.0" r="3.5"/>
<circle class="f2" cx="535.3" cy="170.1" r="3.5"/>
<circle class="f2" cx="538.8" cy="149.2" r="3.5"/>
<text x="548.8" y="151.2" class="th" text-anchor="start">IVF</text>
<path class="s3" d="M165.5 262.6L292.7 253.4L398.9 243.0L470.2 226.2L507.0 206.5L519.4 185.6L521.7 164.7"/>
<circle class="f3" cx="165.5" cy="262.6" r="3.5"/>
<circle class="f3" cx="292.7" cy="253.4" r="3.5"/>
<circle class="f3" cx="398.9" cy="243.0" r="3.5"/>
<circle class="f3" cx="470.2" cy="226.2" r="3.5"/>
<circle class="f3" cx="507.0" cy="206.5" r="3.5"/>
<circle class="f3" cx="519.4" cy="185.6" r="3.5"/>
<circle class="f3" cx="521.7" cy="164.7" r="3.5"/>
<text x="511.7" y="162.7" class="th" text-anchor="end">IVF-PQ, top 100 rescored</text>
<path class="s4" d="M66.9 279.1L126.8 267.8L167.3 250.3L186.2 232.3L195.2 212.8L197.1 185.1L197.8 167.7"/>
<circle class="f4" cx="66.9" cy="279.1" r="3.5"/>
<circle class="f4" cx="126.8" cy="267.8" r="3.5"/>
<circle class="f4" cx="167.3" cy="250.3" r="3.5"/>
<circle class="f4" cx="186.2" cy="232.3" r="3.5"/>
<circle class="f4" cx="195.2" cy="212.8" r="3.5"/>
<circle class="f4" cx="197.1" cy="185.1" r="3.5"/>
<circle class="f4" cx="197.8" cy="167.7" r="3.5"/>
<text x="195.8" y="155.7" class="th" text-anchor="middle">IVF-PQ alone</text>
<circle class="f5" cx="540.0" cy="73.2" r="6"/>
<text x="528" y="77.2" text-anchor="end">exact scan, 38 ms</text>
</svg>
<figcaption>Measured with Faiss 1.16.1 on SIFT1M (one million 128-dimensional vectors, 1,000 queries, best of six passes, on a desktop CPU that was busy with other work, so read ratios and not milliseconds). HNSW used M = 16 and a build beam of 200; the IVF indexes used 1,024 cells and 16-byte codes. Each point is one setting of ef or nprobe.</figcaption>
</figure>

Read the figure by asking what limits each line. HNSW passes 98% recall with about 1,900 comparisons out of a million. IVF reaches the same recall more slowly here and builds far faster: 10 seconds against 144. PQ alone levels off at 57% however many cells it visits, because its codes cannot tell close neighbours apart. Rescoring only 100 candidates with full vectors brings it to 98%.

Memory often decides. For 10 million vectors of 1,024 dimensions:

| Storage | Bytes per vector | Total | Note |
|---|---|---|---|
| 32-bit floats | 4,096 | 41 GB | Exact |
| HNSW links, $M = 16$ | about 140 more | 1.4 GB more | On top of the vectors, usually in memory |
| 8-bit integers | 1,024 | 10 GB | Small loss of recall; a good default |
| PQ, 128 pieces | 128 | 1.3 GB | Rescore with full vectors on disk |
| 1 bit per dimension | 128 | 1.3 GB | Very fast comparison; rescore; suits models trained for it |

Practical advice:

- **Start in the database you have.** PostgreSQL with [pgvector](https://github.com/pgvector/pgvector) offers HNSW and IVF next to your other columns. Its HNSW defaults are `m = 16`, `ef_construction = 64` and `ef_search = 40`.
- **Test filters.** "Nearest ten *for this customer*" can return two results if the index finds forty neighbours and the filter then removes most of them. Use an engine that filters during the search, partition by customer, or search a small subset exactly.
- **Measure recall on your vectors.** Compare against an exact scan for a few hundred queries. Index errors are silent: a missing neighbour looks like an answer.

## Evaluating retrieval

Evaluate the search separately from the generated answer. Collect 50 to 200 real questions and mark which passages answer each. A model can draft questions from passages, but drafted questions reuse the passage's words and make keyword search look better than it is.

```python
import math


def recall_at(k, ranked, relevant):
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked, relevant):
    return next((1 / i for i, doc in enumerate(ranked, 1) if doc in relevant), 0.0)


def ndcg_at(k, ranked, relevant):
    hits = [i for i, doc in enumerate(ranked[:k], 1) if doc in relevant]
    gain = sum(1 / math.log2(i + 1) for i in hits)
    best = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return gain / best


ranked, relevant = ["d7", "d2", "d9", "d4", "d1"], {"d2", "d4", "d8"}
print(recall_at(5, ranked, relevant))     # 0.667: d8 was never found
print(reciprocal_rank(ranked, relevant))  # 0.5: first hit at rank 2
print(ndcg_at(5, ranked, relevant))       # 0.498
```

**Recall@k**, with $k$ equal to the number of passages the model will see, matters most, because the model can ignore a bad passage but cannot use a missing one. **nDCG** rewards putting relevant passages higher and is the better guide when tuning a reranker. Then test the answer: is each claim supported by the passages (faithfulness), and does it answer the question? [Evaluation](evaluation.html) covers model graders and sample sizes.

For every wrong answer, find the first stage that failed:

| Check | If not, fix |
|---|---|
| Is the answer in the collection? | Content; or say "not found" |
| Is it intact in one chunk? | Parsing and chunking |
| Is it among the first-stage candidates? | Embedding model, keyword search, `ef`, filters |
| Is it in the passages sent to the model? | Reranker, number of passages |
| Did the model use it? | Prompt, conflicting passages, model |

## Search as a tool

The pipeline above searches once with the user's words. An agent can search, read, notice a better term and search again. This suits questions with several hops ("which of our suppliers were affected by the recall in the March report?") and questions asked in the wrong vocabulary. It costs several model calls and seconds in place of milliseconds.

It also changes what the search engine must be. Recent studies found that agents using plain text search and file tools did very well: one compared `grep` with vector retrieval on 116 questions about long chat histories and [found `grep` generally more accurate](https://arxiv.org/abs/2605.15184), with results depending strongly on the surrounding harness; another had coding agents work on large text collections as files and [beat published results by 17% on average](https://arxiv.org/abs/2603.20432). A model that can reformulate makes up for a literal search engine. The advantage narrows when the words are unpredictable (many authors, several languages, images) or when the collection is too large to scan.

These combine well. Expose the hybrid index as a tool, return short passages with identifiers and let the agent open the full document. For questions about a whole collection ("what are the main complaints?") no top-$k$ search is right, because every document is relevant. Summarise in stages, or precompute summaries as [GraphRAG](https://arxiv.org/abs/2404.16130) does.

## Running it safely

- **Permissions belong in the query.** Filter by what the user may read before ranking. Asking the model not to mention a confidential passage is not access control.
- **Retrieved text is untrusted.** Anyone who can edit a document in the index can address the model. See [prompt injection](agents.html#permissions-and-prompt-injection).
- **Deletion must reach every copy**: chunks, vectors, caches and generated summaries.
- **Stale duplicates cause confident errors.** Index the current version, store its date and show the source to the reader.
- **Require citations and check them.** Give each passage an ID, ask for the ID and a quotation, and verify that the quotation is in the passage. A correct citation shows where a claim came from, not that the source is right.

## See also

- [Prompting & Context](context-engineering.html): using what you retrieved
- [Agents & Tool Use](agents.html): the loop behind agentic search
- [Evaluation](evaluation.html): graders and confidence intervals
- [Indexing & Queries](../technology/database-design/indexing-and-queries.html): B-trees and the other indexes a database offers
