---
layout: docs
title: "Database Design: Storage Engines & Recovery"
description: "How a database lays rows out on disk, caches pages, chooses between B+ trees and LSM trees, and uses a write-ahead log to survive a crash."
permalink: /docs/technology/database-design/storage-internals.html
---

The **storage engine** turns logical operations ("insert this row", "find rows where `id = 42`") into reads and writes of fixed-size pages, and guarantees that committed data survives a crash. Most of its design follows from two facts about hardware: storage moves data in blocks rather than rows, and forcing data to durable media is slow compared with changing it in memory. Knowing how engines deal with those facts explains behaviour you will meet in practice: why random primary keys hurt InnoDB, why a commit is one `fsync` however many pages it touched, why an LSM store can stall under steady load, and what a crash can and cannot lose.

Backups, vacuuming and tuning build on these mechanisms and are covered in [Operations & Monitoring](operations-and-monitoring.html).

## The Storage Stack

```mermaid
flowchart TB
    Q["SQL statement"] --> EX["Executor<br/>(scans, joins, index lookups)"]
    EX --> AM["Access methods<br/>heap / B+ tree / LSM"]
    AM --> BP["Buffer pool<br/>cached pages in RAM"]
    BP -- "miss: read page" --> FS["Data files"]
    BP -- "evict dirty page" --> FS
    AM -- "every change" --> WAL["Write-ahead log<br/>sequential, fsync on commit"]
    WAL --> DISK[("Durable storage")]
    FS --> DISK
```

Two write paths run side by side. Changes are recorded **sequentially** in the write-ahead log, which is flushed at commit, and applied to cached pages in memory, which are written back to the data files **lazily**, in the background. Durability comes from the log; performance comes from not having to write data pages synchronously.

## Pages and On-Disk Layout

Databases do not read or write individual rows. They move fixed-size **pages** (also called blocks): 8 KB in PostgreSQL, 16 KB by default in MySQL InnoDB, 8 KB in SQL Server and Oracle (configurable). Fetching a page costs about the same whether you need one row from it or all of them, so the engine's goal is to make each page read useful.

Most row stores use a **slotted page** layout:

<figure class="fig">
<svg viewBox="0 0 720 240" role="img" aria-label="A slotted page: header, slot array growing right, free space, and tuples packed from the end growing left. An index entry points to a slot, which points to a tuple.">
  <defs><marker id="sp-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="150" y="30" width="550" height="150" rx="4"/>
  <rect class="w1" x="150" y="30" width="110" height="150" rx="4"/>
  <text x="205" y="58" class="th" text-anchor="middle">Header</text>
  <text x="205" y="82" class="t2" text-anchor="middle">page LSN</text>
  <text x="205" y="102" class="t2" text-anchor="middle">checksum</text>
  <text x="205" y="122" class="t2" text-anchor="middle">free-space</text>
  <text x="205" y="139" class="t2" text-anchor="middle">pointers</text>
  <rect class="w2" x="264" y="30" width="32" height="150" rx="4"/>
  <text x="280" y="110" class="th" text-anchor="middle">1</text>
  <rect class="hot" x="298" y="30" width="32" height="150" rx="4"/>
  <text x="314" y="110" class="th" text-anchor="middle">2</text>
  <rect class="w2" x="332" y="30" width="32" height="150" rx="4"/>
  <text x="348" y="110" class="th" text-anchor="middle">3</text>
  <rect class="w2" x="366" y="30" width="32" height="150" rx="4"/>
  <text x="382" y="110" class="th" text-anchor="middle">4</text>
  <text x="445" y="100" class="t2" text-anchor="middle">free</text>
  <text x="445" y="118" class="t2" text-anchor="middle">space</text>
  <path class="edge" d="M402 140H424" marker-end="url(#sp-a)"/>
  <path class="edge" d="M488 140H466" marker-end="url(#sp-a)"/>
  <rect class="w3" x="490" y="30" width="40" height="150" rx="4"/>
  <text x="510" y="102" class="t2" text-anchor="middle">tuple</text>
  <text x="510" y="122" class="th" text-anchor="middle">4</text>
  <rect class="w3" x="533" y="30" width="62" height="150" rx="4"/>
  <text x="564" y="102" class="t2" text-anchor="middle">tuple</text>
  <text x="564" y="122" class="th" text-anchor="middle">3</text>
  <rect class="hot" x="598" y="30" width="40" height="150" rx="4"/>
  <text x="618" y="102" class="t2" text-anchor="middle">tuple</text>
  <text x="618" y="122" class="th" text-anchor="middle">2</text>
  <rect class="w3" x="641" y="30" width="57" height="150" rx="4"/>
  <text x="669.5" y="102" class="t2" text-anchor="middle">tuple</text>
  <text x="669.5" y="122" class="th" text-anchor="middle">1</text>
  <path class="edge" d="M314 180V212H618V184" marker-end="url(#sp-a)"/>
  <text x="466" y="230" class="t2" text-anchor="middle">slot 2 stores the byte offset of tuple 2</text>
  <rect class="box" x="14" y="30" width="108" height="54" rx="4"/>
  <text x="68" y="52" class="t2" text-anchor="middle">index entry</text>
  <text x="68" y="72" class="tm" text-anchor="middle">(17, 2)</text>
  <path class="edge" d="M122 57H136V14H314V26" marker-end="url(#sp-a)"/>
  <text x="14" y="108" class="t2">page 17, slot 2</text>
</svg>
<figcaption>The slot adds one hop, and buys freedom to move things. Compacting the page rewrites the offsets inside the slots; the address (17, 2) held by every index stays valid.</figcaption>
</figure>

A row is addressed by *(page number, slot number)*, which PostgreSQL calls the **TID** or `ctid`.

The page header's **LSN** (log sequence number) records the last WAL record applied to the page, which is how recovery knows whether a change still needs to be redone. The **checksum** detects corruption from bad disks or firmware; PostgreSQL 18 enables data checksums by default for newly initialized clusters.

### Heap Tables vs. Clustered Indexes

Engines disagree on where rows physically live:

| | Heap-organized (PostgreSQL, Oracle default) | Index-organized / clustered (InnoDB, SQL Server clustered tables) |
|---|---|---|
| Row storage | Unordered heap file; rows go wherever there is space | Leaf pages of the primary-key B+ tree |
| Secondary index entry | Key → TID (physical location) | Key → primary key value |
| Primary-key range scan | Index scan plus random heap fetches | Sequential leaf scan — very fast |
| Secondary-index lookup | One index descent plus one heap fetch | Two descents (secondary, then primary) |
| Effect of a random primary key (UUIDv4) | Mild: only the PK index fragments | Severe: every insert lands on a random leaf page, causing page splits and a cold cache |

To see the size of the effect, take a clustered table of 100 million rows at 100 rows per 16 KB leaf: a million leaf pages, or 16 GB. Inserting 10,000 rows with increasing keys fills about 100 new pages. Inserting 10,000 rows with random keys touches about 9,950 different existing pages, each of which must be read if it is not cached and written back later.

This is why InnoDB schemas favour compact, monotonically increasing primary keys. Time-ordered identifiers such as **UUIDv7** (RFC 9562; native `uuidv7()` in PostgreSQL 18) keep global uniqueness while inserting at the right-hand edge of the index.

### Large Values

A tuple must fit within a page. Larger values are moved out of line: PostgreSQL's **TOAST** compresses and slices values over about 2 KB into a side table (compressing with `pglz`, or `lz4`, which became the default in PostgreSQL 19); InnoDB stores long `BLOB`/`TEXT`/`JSON` values on overflow pages. Wide columns you rarely read therefore cost little on scans that do not touch them — but `SELECT *` pays to reassemble them.

## Buffer Pool: Your Database's Cache

The **buffer pool** is a fixed array of page-sized frames in shared memory, plus a hash table mapping page IDs to frames. Every page access goes through it: on a hit the page is returned from RAM; on a miss the engine picks a victim frame, writes it out first if it is **dirty** (modified since it was read), and reads the requested page in. A page in use is **pinned** so it cannot be evicted mid-operation.

```python
class BufferPool:
    """Sketch of a buffer pool with LRU eviction and write-back of dirty pages."""

    def __init__(self, capacity_pages, disk, wal):
        self.capacity = capacity_pages
        self.frames = OrderedDict()   # page_id -> Page (ordered by recency)
        self.disk, self.wal = disk, wal

    def get_page(self, page_id):
        if page_id in self.frames:                # hit
            self.frames.move_to_end(page_id)
            return self.frames[page_id]
        if len(self.frames) >= self.capacity:     # miss: make room
            self._evict()
        page = self.disk.read(page_id)
        self.frames[page_id] = page
        return page

    def _evict(self):
        for page_id, page in self.frames.items():       # least recently used first
            if page.pin_count == 0:
                if page.dirty:
                    self.wal.flush_up_to(page.lsn)       # WAL rule: log before data
                    self.disk.write(page_id, page)
                del self.frames[page_id]
                return
        raise RuntimeError("all pages pinned")
```

Note the `flush_up_to(page.lsn)` before writing a dirty page: a page may never reach disk before the log records describing its changes. That is the write-ahead rule, and the buffer pool is where it is enforced.

Plain LRU performs badly for databases because a single large sequential scan evicts the entire working set. Real engines use scan-resistant policies:

- **PostgreSQL** uses a **clock-sweep** approximation of LRU with per-buffer usage counts, and gives large sequential scans, `VACUUM`, and bulk writes a small **ring buffer** so they recycle a few frames instead of flushing the cache.
- **InnoDB** splits its LRU list into a *young* and an *old* sublist; newly read pages enter at the midpoint (by default 3/8 from the tail) and are promoted only if accessed again after `innodb_old_blocks_time`.

The two engines also differ in how they relate to the OS page cache. InnoDB is typically configured with `innodb_flush_method = O_DIRECT` and a buffer pool of 50–75% of RAM, bypassing the OS cache. PostgreSQL uses buffered I/O and relies on the OS cache as a second tier, so `shared_buffers` is conventionally about 25% of RAM, with `effective_cache_size` telling the planner how much the OS is likely caching. PostgreSQL 18 added an **asynchronous I/O** subsystem (`io_method = worker` by default, or `io_uring` on Linux) that issues reads ahead for sequential scans, bitmap heap scans, and vacuum instead of waiting on each one; PostgreSQL 19 sizes the pool of I/O workers automatically.

```sql
-- PostgreSQL: share of block requests served from shared_buffers
-- (OS-cache hits count as "reads" here, so this understates the real hit rate)
SELECT datname,
       round(blks_hit * 100.0 / nullif(blks_hit + blks_read, 0), 2) AS hit_pct
FROM pg_stat_database
WHERE datname = current_database();
```

A frame-and-page-table view of the same structure, with the clock algorithm and per-query work memory, is in [Indexing & Query Execution](indexing-and-queries.html#memory-management-internals).

## B+ Trees

The **B+ tree** is the default index structure in essentially every relational database. It is a balanced search tree whose nodes are pages:

- **Internal nodes** hold only separator keys and child pointers, so each page holds hundreds of entries.
- **Leaf nodes** hold the keys plus either the row itself (clustered index) or a pointer to it, and are linked to their siblings so range scans walk sideways without returning to the root.
- Every leaf is at the same depth.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 288" role="img" aria-label="B+ tree with a root holding 40 and 80, three internal pages and nine linked leaves. The path to key 62 goes through the middle child to leaf 55 to 69, and a range scan continues along two sibling links.">
  <defs><marker id="bt-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="edge" d="M320 50L115 100"/>
  <path class="sa" d="M360 50V96" marker-end="url(#bt-a)"/>
  <path class="edge" d="M400 50L605 100"/>
  <path class="edge" d="M75 134L44 200"/>
  <path class="edge" d="M115 134L123 200"/>
  <path class="edge" d="M155 134L202 200"/>
  <path class="edge" d="M320 134L281 200"/>
  <path class="sa" d="M360 134L360 196" marker-end="url(#bt-a)"/>
  <path class="edge" d="M400 134L439 200"/>
  <path class="edge" d="M565 134L518 200"/>
  <path class="edge" d="M605 134L597 200"/>
  <path class="edge" d="M645 134L676 200"/>
  <rect class="hot" x="300" y="16" width="120" height="34" rx="4"/>
  <path class="grid" d="M360 16V50"/>
  <text x="330" y="38" class="tm" text-anchor="middle">40</text>
  <text x="390" y="38" class="tm" text-anchor="middle">80</text>
  <rect class="box" x="55" y="100" width="120" height="34" rx="4"/>
  <path class="grid" d="M115 100V134"/>
  <text x="85" y="122" class="tm" text-anchor="middle">10</text>
  <text x="145" y="122" class="tm" text-anchor="middle">25</text>
  <rect class="hot" x="300" y="100" width="120" height="34" rx="4"/>
  <path class="grid" d="M360 100V134"/>
  <text x="330" y="122" class="tm" text-anchor="middle">55</text>
  <text x="390" y="122" class="tm" text-anchor="middle">70</text>
  <rect class="box" x="545" y="100" width="120" height="34" rx="4"/>
  <path class="grid" d="M605 100V134"/>
  <text x="575" y="122" class="tm" text-anchor="middle">90</text>
  <text x="635" y="122" class="tm" text-anchor="middle">95</text>
  <rect class="box" x="9" y="200" width="70" height="36" rx="4"/>
  <text x="44" y="223" class="tm" text-anchor="middle">1–9</text>
  <path class="edge" d="M79 218H87" marker-end="url(#bt-a)"/>
  <rect class="box" x="88" y="200" width="70" height="36" rx="4"/>
  <text x="123" y="223" class="tm" text-anchor="middle">10–24</text>
  <path class="edge" d="M158 218H166" marker-end="url(#bt-a)"/>
  <rect class="box" x="167" y="200" width="70" height="36" rx="4"/>
  <text x="202" y="223" class="tm" text-anchor="middle">25–39</text>
  <path class="edge" d="M237 218H245" marker-end="url(#bt-a)"/>
  <rect class="box" x="246" y="200" width="70" height="36" rx="4"/>
  <text x="281" y="223" class="tm" text-anchor="middle">40–54</text>
  <path class="edge" d="M316 218H324" marker-end="url(#bt-a)"/>
  <rect class="hot" x="325" y="200" width="70" height="36" rx="4"/>
  <text x="360" y="223" class="tm" text-anchor="middle">55–69</text>
  <path class="sa" d="M395 218H403" marker-end="url(#bt-a)"/>
  <rect class="w1" x="404" y="200" width="70" height="36" rx="4"/>
  <text x="439" y="223" class="tm" text-anchor="middle">70–79</text>
  <path class="sa" d="M474 218H482" marker-end="url(#bt-a)"/>
  <rect class="w1" x="483" y="200" width="70" height="36" rx="4"/>
  <text x="518" y="223" class="tm" text-anchor="middle">80–89</text>
  <path class="edge" d="M553 218H561" marker-end="url(#bt-a)"/>
  <rect class="box" x="562" y="200" width="70" height="36" rx="4"/>
  <text x="597" y="223" class="tm" text-anchor="middle">90–94</text>
  <path class="edge" d="M632 218H640" marker-end="url(#bt-a)"/>
  <rect class="box" x="641" y="200" width="70" height="36" rx="4"/>
  <text x="676" y="223" class="tm" text-anchor="middle">95+</text>
  <text x="432" y="38" class="t2">40 ≤ 62 &lt; 80: middle child</text>
  <path class="edge" d="M325 246V256H553V246"/>
  <text x="439" y="276" class="t2" text-anchor="middle">BETWEEN 62 AND 85 reads three leaves</text>
  <text x="8" y="38" class="t2">root</text>
  <text x="180" y="121" class="t2">internal pages</text>
  <text x="8" y="258" class="t2">leaves</text>
</svg>
<figcaption>Finding key 62 touches one page per level. A range scan descends once, then follows sibling links and never returns to the root.</figcaption>
</figure>

**Why the tree is so shallow.** The height is logarithmic in the number of keys with a very large base, the **fan-out** $f$ (entries per internal page). With 8 KB pages and roughly 16-byte entries, $f$ is in the hundreds, so

$$
\text{height} \approx \left\lceil \log_f N \right\rceil, \qquad f = 500:\ \ 500^3 = 1.25 \times 10^8 .
$$

Three levels address over a hundred million rows, and the root and internal levels are almost always cached, so a point lookup typically costs one or two physical reads.

**Inserts and splits.** An insert finds the target leaf and adds the key in sorted position. If the leaf is full it **splits**: half the entries move to a new page and a separator key is inserted into the parent, which may split in turn; a root split is the only way the tree grows taller. Deletes may merge under-full nodes, though many engines simply leave space to be reused.

```python
def insert(tree, key, value):
    leaf = tree.find_leaf(key)              # root-to-leaf descent
    leaf.insert_sorted(key, value)
    node = leaf
    while node.overflowing():
        left, sep, right = node.split()     # right half moves to a new page
        parent = node.parent or tree.new_root(left)
        parent.insert_child(sep, right)     # may overflow the parent
        node = parent
```

Practical consequences:

- **Sequential keys fill pages; random keys fragment them.** Right-edge inserts leave pages nearly full, while random inserts split pages throughout the tree, leaving them about 69% full on average ($\ln 2$, a classic result) and touching many pages. PostgreSQL's `fillfactor` (and InnoDB's `innodb_fill_factor` for sorted index builds) reserve headroom for later updates.
- **Updates in place are cheap only when indexed columns do not change.** PostgreSQL's **HOT** (heap-only tuple) updates avoid touching any index when no indexed column changes and the new version fits on the same page.
- **Concurrency** is handled with short-lived page latches and techniques such as B-link trees (Lehman and Yao), so readers never wait for a split to finish.

Index types beyond the B+ tree — hash, GIN, GiST, BRIN — and how the planner chooses among them are covered in [Indexing & Query Execution](indexing-and-queries.html).

## LSM Trees

A **log-structured merge tree** gives up in-place updates entirely. Writes are buffered in memory and written out as immutable sorted files, which are merged in the background. It trades read cost and background CPU for very cheap, sequential writes, and is the engine behind RocksDB, LevelDB, Cassandra, ScyllaDB, HBase, and many distributed SQL stores (CockroachDB's Pebble, TiKV and YugabyteDB on RocksDB derivatives).

<figure class="fig fig--wide">
<svg viewBox="0 0 720 148" role="img" aria-label="Write path of an LSM tree: a write goes to the WAL and the memtable, a full memtable is flushed to level 0, and compaction merges files into lower levels.">
  <defs><marker id="lp-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text x="70" y="20" class="t2" text-anchor="middle">RAM</text>
  <text x="445" y="20" class="t2" text-anchor="middle">disk: immutable sorted files</text>
  <path class="edge dash" d="M238 10V140"/>
  <rect class="hot" x="8" y="34" width="92" height="44" rx="4"/>
  <text x="54" y="53" class="th" text-anchor="middle">memtable</text>
  <text x="54" y="70" class="t2" text-anchor="middle">sorted map</text>
  <rect class="box" x="128" y="34" width="92" height="44" rx="4"/>
  <text x="174" y="53" class="th" text-anchor="middle">immutable</text>
  <text x="174" y="70" class="t2" text-anchor="middle">being flushed</text>
  <rect class="w1" x="256" y="34" width="104" height="44" rx="4"/>
  <text x="308" y="53" class="th" text-anchor="middle">L0</text>
  <text x="308" y="70" class="t2" text-anchor="middle">may overlap</text>
  <rect class="w2" x="396" y="34" width="130" height="44" rx="4"/>
  <text x="461" y="53" class="th" text-anchor="middle">L1</text>
  <text x="461" y="70" class="t2" text-anchor="middle">no overlap</text>
  <rect class="w2" x="562" y="34" width="150" height="44" rx="4"/>
  <text x="637" y="53" class="th" text-anchor="middle">L2 …</text>
  <text x="637" y="70" class="t2" text-anchor="middle">about T × larger</text>
  <rect class="w3" x="256" y="96" width="104" height="44" rx="4"/>
  <text x="308" y="115" class="th" text-anchor="middle">WAL</text>
  <text x="308" y="132" class="t2" text-anchor="middle">append, fsync</text>
  <path class="edge" d="M100 56H126" marker-end="url(#lp-a)"/>
  <path class="edge" d="M220 56H254" marker-end="url(#lp-a)"/>
  <path class="edge" d="M360 56H394" marker-end="url(#lp-a)"/>
  <path class="edge" d="M526 56H560" marker-end="url(#lp-a)"/>
  <path class="edge" d="M54 118V80" marker-end="url(#lp-a)"/>
  <path class="edge" d="M54 118H254" marker-end="url(#lp-a)"/>
  <text x="12" y="136" class="th">write</text>
  <text x="461" y="96" class="t2" text-anchor="middle">compaction merges files downward,</text>
  <text x="461" y="113" class="t2" text-anchor="middle">dropping overwritten versions</text>
</svg>
<figcaption>Everything that crosses to the disk side is written sequentially. The WAL segment can be discarded once its memtable has been flushed.</figcaption>
</figure>

**Write path.** A write is appended to the WAL and inserted into the **memtable**, an in-memory sorted structure (typically a skip list). When the memtable fills it becomes immutable and is flushed to disk as a **sorted string table (SSTable)**: an immutable file of sorted key-value pairs with a block index and a Bloom filter. Updates and deletes are just newer entries; a delete writes a **tombstone** that shadows older values until compaction removes both.

**Read path.** A point read checks the memtable, then the immutable memtables, then SSTables from newest to oldest, stopping at the first hit. Each SSTable's **Bloom filter** answers "definitely not here" for most files without any disk read (about 1% false positives at 10 bits per key), and the block index locates the right block in the files that remain.

```python
class LSMTree:
    def put(self, key, value):
        self.wal.append(("put", key, value))    # durability first
        self.memtable[key] = value              # sorted map / skip list
        if self.memtable.size_bytes() > self.memtable_limit:
            self.flush()

    def delete(self, key):
        self.put(key, TOMBSTONE)                # deletes are writes

    def get(self, key):
        for table in [self.memtable, *self.immutables, *self.sstables_newest_first()]:
            if table.on_disk and not table.bloom.might_contain(key):
                continue                        # skip an SSTable without I/O
            value = table.get(key)
            if value is not None:
                return None if value is TOMBSTONE else value
        return None
```

### Compaction and Amplification

Compaction merges SSTables, discards overwritten values and expired tombstones, and keeps the number of files a read must consult bounded. The strategy determines the engine's cost profile, usually described by three **amplification** factors:

- **Write amplification** — bytes written to disk per byte written by the application.
- **Read amplification** — disk reads per logical read.
- **Space amplification** — bytes on disk per byte of live data.

{% include lab.html id="lsm-tree" title="Leveled and size-tiered compaction on the same writes" caption="Both trees receive an identical stream of writes. Each block is an SSTable drawn across the key range it covers, so a dense level is a row of narrow blocks. Step with Next flush and watch the outlined blocks: the leveled tree rewrites part of a level almost every time, the tiered tree waits and then rewrites a whole level. Move the look-up key to count the files a read opens. Then raise T and compare the three charts." %}

This is a real implementation at toy scale (32-entry memtable, 64-entry files, 2,048 keys), so the ratios are smaller than in production but the trade-offs are the real ones. After 16,000 random overwrites:

| Size ratio T | Leveled: write / read / space | Tiered: write / read / space |
|---|---|---|
| 2 | 7.1 / 3.9 / 1.9 | 6.6 / 3.5 / 2.1 |
| 4 | 7.3 / 3.3 / 1.3 | 3.5 / 4.7 / 2.3 |
| 10 | 8.0 / 3.2 / 1.6 | 2.3 / 7.6 / 3.3 |

Read is the number of files opened per successful lookup without Bloom filters; read and space are averaged over the second half of the run, and none of these counts includes the WAL. Raising T pushes the two strategies apart: tiering buys cheaper writes with more runs to search and more dead versions on disk. At T = 2 they nearly coincide, since merging every second run is close to always keeping one. Bloom filters remove most of the read penalty for point lookups, but not for range scans, which have to open every run.

**Estimating it.** With $L$ levels below L0 and size ratio $T$, tiering writes each entry once per level, for a write amplification of about $L$. Leveling rewrites an entry each time a file from above lands on its part of the level, up to $T$ times per level, for a worst case near $T \cdot L$; measured values are usually well below that bound. For 1 TB of data over a 256 MB L1 with $T = 10$, $L \approx 1 + \log_{10}(4096) \approx 4.6$, so 5 levels: ingesting 20 MB/s could demand up to 1 GB/s of compaction writes. If the device cannot keep up, L0 files accumulate and the engine throttles or blocks writes, which is the **write stall** seen in RocksDB and Cassandra under sustained load.

The RUM conjecture (Athanassoulis et al., 2016) observes that an access method can optimize at most two of Read, Update, and Memory/space overhead at the expense of the third.

| Strategy | How it works | Write amp. | Read amp. | Space amp. | Used by |
|---|---|---|---|---|---|
| **Leveled** | Each level is one sorted run about 10x larger than the previous; a file is merged into the overlapping files of the next level | High (up to about T, usually 10, per level) | Low | Low (about 1.1x) | RocksDB default (its L0 is tiered), LevelDB, Pebble |
| **Size-tiered / universal** | Accumulate several similar-sized runs, then merge them together | Low | Higher | High: up to about T copies of overwritten keys, plus room for the merge output | Cassandra STCS, RocksDB universal, ScyllaDB |
| **Time-window** | Tier within fixed time buckets; old buckets are never rewritten | Low | Low for recent-time queries | Low with TTLs | Cassandra TWCS for time series |

Cassandra 5.0 introduced the **Unified Compaction Strategy (UCS)**, which parameterizes the spectrum between tiered and leveled behaviour per level (`T4` behaves like size-tiered, `L10` like leveled). The project recommends it for most workloads.

### B+ Tree or LSM?

| | B+ tree | LSM tree |
|---|---|---|
| Write pattern | Random in-place page writes | Sequential appends and merges |
| Write throughput | Moderate; bounded by random I/O and page splits | High; bounded by compaction bandwidth |
| Point reads | One tree descent, predictable | Memtable plus several files (mitigated by Bloom filters) |
| Range scans | Excellent (sorted, linked leaves) | Good, but must merge iterators across levels |
| Space efficiency | Pages partly empty after random inserts | Compact after compaction; temporary bloat before it |
| Latency variance | Low | Compaction can cause stalls if it falls behind |
| Deletes | Immediate space reuse | Tombstones linger until compacted |
| Typical fit | OLTP with mixed reads and writes | Write-heavy ingest, time series, key-value at scale |

On modern NVMe SSDs the gap in raw random-write cost has narrowed, but LSM trees still write less and write sequentially, which also reduces flash wear. Many systems now pick per workload: MySQL can run MyRocks (RocksDB) alongside InnoDB, and MongoDB's WiredTiger is a B-tree engine while most distributed SQL systems use LSM storage underneath.

## Learned Indexes

A B+ tree is built without assuming anything about the keys beyond their order. If the keys follow a pattern, that is wasted knowledge: for the keys 1 to 1,000,000 in a sorted array, the position is `key - 1` and no tree is needed. A **learned index** (Kraska et al., 2018) generalizes this. It fits a model of the function from key to position, predicts, and then searches only the range by which the model is known to be wrong.

The simplest useful form has two levels of straight lines. A root line picks one of many leaf models, and that leaf's line predicts the position. While building, each leaf records its largest error in each direction, so a key that is present always lies inside the window:

```python
import bisect
import numpy as np

def fit(x, y):
    """Least-squares line through the points, as (slope, intercept)."""
    dx = x - x.mean()
    spread = dx @ dx
    slope = dx @ (y - y.mean()) / spread if spread else 0.0
    return slope, y.mean() - slope * x.mean()

class TwoLevelIndex:
    """Predicts positions in a sorted array of distinct integers below 2**53."""

    def __init__(self, keys, models):
        self.keys, self.models = keys, models
        x, y = keys.astype(float), np.arange(len(keys), dtype=float)
        slope, intercept = fit(x, y * models / len(keys))
        self.root = slope, intercept                      # key -> which leaf model
        leaf = np.clip(slope * x + intercept, 0, models - 1).astype(int)
        start = np.searchsorted(leaf, np.arange(models + 1))
        self.leaves = np.zeros((models, 4))               # slope, intercept, error range
        for m, (a, b) in enumerate(zip(start, start[1:])):
            if a < b:
                s, c = fit(x[a:b], y[a:b])
                error = y[a:b] - np.floor(s * x[a:b] + c)
                self.leaves[m] = s, c, error.min(), error.max()

    def window(self, key):
        """Positions [lo, hi) that must hold the key if it is present."""
        slope, intercept = self.root
        m = int(min(max(slope * key + intercept, 0), self.models - 1))
        s, c, low, high = self.leaves[m]
        guess = np.floor(s * key + c)
        n = len(self.keys)
        return int(min(max(guess + low, 0), n)), int(min(max(guess + high + 1, 0), n))

    def find(self, key):
        lo, hi = self.window(key)
        i = bisect.bisect_left(self.keys, key, lo, hi)
        return i if i < hi and self.keys[i] == key else None
```

`find` is exact for present and absent keys. The windows are only guaranteed for keys that were in the array, so a range scan starting at an absent key would also have to check that its window did not stop short.

<figure class="fig fig--wide">
<svg viewBox="0 0 740 300" role="img" aria-label="Left: position against key for one million uniform and lognormal keys. Right: search window left by the model against position, on a logarithmic scale">
<text x="50" y="16" class="th">What the model must learn</text>
<path class="grid" d="M50 250H320"/>
<text x="44" y="254" class="t2" text-anchor="end">0</text>
<path class="grid" d="M50 142H320"/>
<text x="44" y="146" class="t2" text-anchor="end">0.5M</text>
<path class="grid" d="M50 34H320"/>
<text x="44" y="38" class="t2" text-anchor="end">1M</text>
<path class="axis" d="M50 250H320"/>
<text x="50" y="268" class="t2" text-anchor="middle">0</text>
<text x="185" y="268" class="t2" text-anchor="middle">25 bn</text>
<text x="320" y="268" class="t2" text-anchor="middle">50 bn</text>
<text x="185" y="290" class="t2" text-anchor="middle">lognormal key (uniform keys scaled to fit)</text>
<path class="s2" d="M50.0 250.0L50.3 235.6L50.3 233.9L50.3 232.0L50.4 230.0L50.4 227.9L50.5 225.5L50.5 223.1L50.6 220.4L50.7 217.5L50.8 214.5L50.9 211.2L51.0 207.8L51.1 204.2L51.2 200.5L51.4 196.5L51.6 192.4L51.8 188.1L52.0 183.8L52.2 179.2L52.5 174.6L52.8 169.8L53.2 165.0L53.5 160.1L54.0 155.1L54.5 150.0L55.0 145.0L55.7 140.0L56.4 134.9L57.2 129.9L58.1 124.9L59.1 120.0L60.2 115.2L61.4 110.5L62.9 105.9L64.5 101.3L66.3 96.9L68.3 92.7L70.5 88.6L73.1 84.7L76.0 80.9L79.2 77.3L82.8 73.8L86.9 70.5L91.5 67.5L96.6 64.5L102.4 61.8L108.9 59.2L116.3 56.8L124.5 54.5L133.7 52.5L144.1 50.6L155.8 48.8L169.0 47.2L183.7 45.8L200.4 44.4L219.0 43.2L240.0 42.1L263.6 41.1L290.2 40.3L320.0 39.5"/>
<path class="s1 dash" d="M50.0 250.0L63.5 239.2L77.0 228.4L90.5 217.6L104.0 206.8L117.5 196.1L131.0 185.2L144.5 174.4L158.0 163.5L171.5 152.7L185.0 141.9L198.5 131.1L212.0 120.4L225.5 109.6L239.0 98.8L252.5 88.0L266.0 77.1L279.5 66.3L293.0 55.4L306.5 44.7L320.0 34.0"/>
<text x="92" y="92">lognormal</text>
<text x="205" y="150">uniform</text>
<text x="430" y="16" class="th">Window left to search</text>
<path class="grid" d="M430 250H640"/>
<text x="424" y="254" class="t2" text-anchor="end">1</text>
<path class="grid" d="M430 196H640"/>
<text x="424" y="200" class="t2" text-anchor="end">10</text>
<path class="grid" d="M430 142H640"/>
<text x="424" y="146" class="t2" text-anchor="end">100</text>
<path class="grid" d="M430 88H640"/>
<text x="424" y="92" class="t2" text-anchor="end">1,000</text>
<path class="grid" d="M430 34H640"/>
<text x="424" y="38" class="t2" text-anchor="end">10,000</text>
<path class="axis" d="M430 250H640"/>
<text x="430" y="268" class="t2" text-anchor="middle">0</text>
<text x="535" y="268" class="t2" text-anchor="middle">0.5M</text>
<text x="640" y="268" class="t2" text-anchor="middle">1M</text>
<text x="535" y="290" class="t2" text-anchor="middle">position of the key</text>
<path class="s2" d="M431.1 54.3L433.1 54.3L435.2 54.3L437.4 54.3L439.4 54.3L441.6 54.3L443.6 54.3L445.8 54.3L447.9 54.3L449.9 55.1L452.1 60.9L454.1 60.9L456.2 60.9L458.4 60.9L460.4 60.9L462.6 60.9L464.6 60.9L466.8 62.3L468.9 74.0L470.9 74.0L473.1 74.0L475.1 74.0L477.2 74.0L479.4 74.5L481.4 82.2L483.6 82.2L485.6 82.2L487.8 82.2L489.9 83.6L491.9 88.7L494.1 88.7L496.1 88.7L498.2 89.7L500.4 93.4L502.4 93.4L504.6 93.4L506.6 98.1L508.8 99.6L510.9 99.6L513.0 103.1L515.0 104.0L517.1 104.8L519.2 108.9L521.4 108.9L523.5 116.2L525.5 117.9L527.6 130.3L529.8 137.7L531.9 124.4L534.0 122.3L536.0 123.7L538.1 121.0L540.2 118.1L542.4 123.9L544.5 126.5L546.5 127.3L548.6 125.6L550.8 133.6L552.9 138.0L555.0 129.5L557.0 126.5L559.1 141.9L561.2 135.8L563.4 137.2L565.5 145.4L567.5 139.6L569.6 141.8L571.8 134.9L573.9 148.2L576.0 148.4L578.0 151.4L580.1 142.3L582.2 146.7L584.4 150.0L586.5 147.6L588.5 153.0L590.6 151.2L592.8 152.5L594.9 154.1L597.0 154.0L599.0 154.5L601.1 153.6L603.2 160.7L605.4 158.7L607.5 161.7L609.5 163.1L611.6 166.0L613.8 165.9L615.9 171.0L618.0 170.4L620.0 173.4L622.1 176.7L624.2 178.0L626.4 181.7L628.5 184.8L630.5 190.2L632.6 194.2L634.8 201.0L636.9 212.3L639.0 105.9"/>
<text x="648" y="109.9">lognormal</text>
<path class="s1 dash" d="M431.1 192.3L433.1 192.0L435.2 192.0L437.4 192.7L439.4 193.2L441.6 192.2L443.6 192.4L445.8 192.7L447.9 193.5L449.9 192.8L452.1 192.2L454.1 192.6L456.2 193.1L458.4 191.4L460.4 192.5L462.6 193.2L464.6 192.0L466.8 193.0L468.9 193.3L470.9 193.9L473.1 193.8L475.1 192.9L477.2 193.1L479.4 192.7L481.4 192.9L483.6 192.3L485.6 192.2L487.8 192.0L489.9 192.1L491.9 192.9L494.1 192.3L496.1 192.9L498.2 192.7L500.4 193.1L502.4 192.7L504.6 193.3L506.6 192.0L508.8 192.4L510.9 192.1L513.0 193.0L515.0 193.1L517.1 192.1L519.2 192.2L521.4 191.9L523.5 192.9L525.5 192.2L527.6 192.5L529.8 192.4L531.9 192.5L534.0 192.7L536.0 193.2L538.1 192.8L540.2 193.2L542.4 192.1L544.5 192.0L546.5 192.4L548.6 191.9L550.8 193.0L552.9 193.0L555.0 193.0L557.0 192.0L559.1 193.5L561.2 192.6L563.4 192.3L565.5 193.4L567.5 192.9L569.6 191.9L571.8 193.0L573.9 191.8L576.0 192.8L578.0 191.8L580.1 191.9L582.2 193.2L584.4 192.6L586.5 192.6L588.5 193.5L590.6 192.9L592.8 193.1L594.9 192.1L597.0 192.3L599.0 192.0L601.1 193.7L603.2 192.5L605.4 192.3L607.5 192.7L609.5 192.4L611.6 192.3L613.8 193.2L615.9 190.5L618.0 192.2L620.0 193.7L622.1 193.8L624.2 192.8L626.4 192.7L628.5 193.2L630.5 192.4L632.6 193.2L634.8 192.6L636.9 192.5L639.0 191.6"/>
<text x="648" y="195.6">uniform</text>
</svg>
<figcaption>One million keys, 10,000 leaf models. Uniform keys are nearly a straight line, and every leaf model gets a similar, small share. Lognormal keys rise so steeply at first that the root line sends 98,522 of them to a single leaf, whose window is 4,214 positions. The right-hand curves are averages over 10,000 neighbouring keys; the last one jumps because the 1,175 largest keys, spread over a huge range, share the final leaf. The left axis omits the largest 2.5% of lognormal keys.</figcaption>
</figure>

Averages over 20,000 lookups of present keys, all searching the same 8 MB sorted array of 64-bit integers. The B-tree has 256 entries of 16 bytes per 4 KB node. "Cache lines" counts the distinct 64-byte lines read, including the index's own:

| Index | Extra space | Uniform: comparisons | Uniform: cache lines | Lognormal: comparisons | Lognormal: cache lines |
|---|---:|---:|---:|---:|---:|
| Binary search | 0 | 20.0 | 16.9 | 19.9 | 16.9 |
| B-tree, inner nodes | 63 KB | 20.0 | 13.3 | 20.1 | 13.3 |
| Two-level model, 1,000 leaves | 32 KB | 6.3 | 3.3 | 14.1 | 11.0 |
| Two-level model, 10,000 leaves | 320 KB | 4.7 | 2.5 | 9.2 | 6.2 |

The B-tree costs the same whatever the keys are. The model is far better on smooth data and loses most of its lead on skewed data, unless it is given more space than the tree. The comparison also flatters the model: a B-tree laid out for the CPU cache, with 8 keys per 64-byte node, needs about $\log_8 10^6 \approx 7$ lines. And if the array is on disk, both read about one data page, because the B-tree's 63 KB is always cached.

**Where the idea stands (December 2026).**

- **Read-only, in memory, it works.** The [SOSD benchmark study](https://arxiv.org/abs/2006.12804) found learned indexes ahead of conventional ones on dense in-memory arrays of real data. Sorted files that are never modified, such as SSTables, are the natural home: a [Google experiment in Bigtable](https://arxiv.org/abs/2012.12501) replaced the two-level block index and measured 36% lower mean latency for point lookups. The authors called the results preliminary.
- **Inserts are the hard part.** One insert at the front of the array above moves every key and invalidates every model. Updatable designs such as ALEX leave gaps in the array and split or refit nodes. An [evaluation on ten datasets](https://arxiv.org/abs/2207.02900) found the best of them ahead of conventional indexes in most single-threaded tests, less so with many threads, and at best 3.2 times smaller once their leaves are counted. Others, such as the PGM-index, choose the segments so that the error never exceeds a chosen bound.
- **It is not in the database you use.** The authors of a 2026 prototype that put ALEX+ into PostgreSQL, [PostLearn](https://doi.org/10.1145/3805687.3806257), knew of no relational database that offers a learned index. Theirs reached up to 1.5 times the speed of the built-in B-tree on selected read-only workloads, less than in isolation, because the rest of the query still has to run. Concurrency across processes, transactions and persistence were left as future work.

The practical lesson carries over to ordinary indexes: predictable keys are cheap keys. BRIN exploits the same regularity with a minimum and maximum per block range.

## Row vs. Column Storage

Everything above assumes **row-oriented** storage: all columns of a row are stored together, which suits OLTP, where queries read or write whole rows by key. Analytical queries are different — they scan millions of rows but only a handful of columns.

**Column-oriented** storage keeps each column in its own contiguous segments. A query reads only the columns it references; values of one type stored together compress very well (run-length, dictionary, delta, and bit-packing encodings often achieve 5–10x); and the executor can process them in **vectorized** batches with SIMD instructions. The costs are slow single-row inserts and updates, usually handled by buffering writes in a row-oriented delta store and merging them into column segments in the background.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 240" role="img" aria-label="The same four-row, four-column table stored row by row and column by column. A sum over one column reads everything in the row layout and one segment in the column layout.">
  <text x="20" y="22" class="th">Table</text>
  <text x="45" y="46" class="t2" text-anchor="middle">id</text>
  <rect class="w1" x="24" y="54" width="42" height="20" rx="2"/>
  <rect class="w1" x="24" y="78" width="42" height="20" rx="2"/>
  <rect class="w1" x="24" y="102" width="42" height="20" rx="2"/>
  <rect class="w1" x="24" y="126" width="42" height="20" rx="2"/>
  <text x="91" y="46" class="t2" text-anchor="middle">cust</text>
  <rect class="w2" x="70" y="54" width="42" height="20" rx="2"/>
  <rect class="w2" x="70" y="78" width="42" height="20" rx="2"/>
  <rect class="w2" x="70" y="102" width="42" height="20" rx="2"/>
  <rect class="w2" x="70" y="126" width="42" height="20" rx="2"/>
  <text x="137" y="46" class="t2" text-anchor="middle">date</text>
  <rect class="w3" x="116" y="54" width="42" height="20" rx="2"/>
  <rect class="w3" x="116" y="78" width="42" height="20" rx="2"/>
  <rect class="w3" x="116" y="102" width="42" height="20" rx="2"/>
  <rect class="w3" x="116" y="126" width="42" height="20" rx="2"/>
  <text x="183" y="46" class="t2" text-anchor="middle">total</text>
  <rect class="w4" x="162" y="54" width="42" height="20" rx="2"/>
  <rect class="w4" x="162" y="78" width="42" height="20" rx="2"/>
  <rect class="w4" x="162" y="102" width="42" height="20" rx="2"/>
  <rect class="w4" x="162" y="126" width="42" height="20" rx="2"/>
  <text x="114" y="176" class="tm" text-anchor="middle">SELECT sum(total)</text>
  <text x="240" y="22" class="th">Row store: rows packed one after another</text>
  <rect class="w1" x="240" y="34" width="26" height="30" rx="2"/>
  <rect class="w2" x="268" y="34" width="26" height="30" rx="2"/>
  <rect class="w3" x="296" y="34" width="26" height="30" rx="2"/>
  <rect class="w4" x="324" y="34" width="26" height="30" rx="2"/>
  <rect class="w1" x="352" y="34" width="26" height="30" rx="2"/>
  <rect class="w2" x="380" y="34" width="26" height="30" rx="2"/>
  <rect class="w3" x="408" y="34" width="26" height="30" rx="2"/>
  <rect class="w4" x="436" y="34" width="26" height="30" rx="2"/>
  <rect class="w1" x="464" y="34" width="26" height="30" rx="2"/>
  <rect class="w2" x="492" y="34" width="26" height="30" rx="2"/>
  <rect class="w3" x="520" y="34" width="26" height="30" rx="2"/>
  <rect class="w4" x="548" y="34" width="26" height="30" rx="2"/>
  <rect class="w1" x="576" y="34" width="26" height="30" rx="2"/>
  <rect class="w2" x="604" y="34" width="26" height="30" rx="2"/>
  <rect class="w3" x="632" y="34" width="26" height="30" rx="2"/>
  <rect class="w4" x="660" y="34" width="26" height="30" rx="2"/>
  <path class="edge" d="M240 74V82H686V74"/>
  <text x="240" y="100" class="t2">the scan reads every byte to use a quarter of them</text>
  <text x="240" y="136" class="th">Column store: one segment per column</text>
  <rect class="box" x="240" y="148" width="22" height="30" rx="2"/>
  <rect class="box" x="264" y="148" width="22" height="30" rx="2"/>
  <rect class="box" x="288" y="148" width="22" height="30" rx="2"/>
  <rect class="box" x="312" y="148" width="22" height="30" rx="2"/>
  <text x="287" y="196" class="t2" text-anchor="middle">id</text>
  <rect class="box" x="356" y="148" width="22" height="30" rx="2"/>
  <rect class="box" x="380" y="148" width="22" height="30" rx="2"/>
  <rect class="box" x="404" y="148" width="22" height="30" rx="2"/>
  <rect class="box" x="428" y="148" width="22" height="30" rx="2"/>
  <text x="403" y="196" class="t2" text-anchor="middle">cust</text>
  <rect class="box" x="472" y="148" width="22" height="30" rx="2"/>
  <rect class="box" x="496" y="148" width="22" height="30" rx="2"/>
  <rect class="box" x="520" y="148" width="22" height="30" rx="2"/>
  <rect class="box" x="544" y="148" width="22" height="30" rx="2"/>
  <text x="519" y="196" class="t2" text-anchor="middle">date</text>
  <rect class="w4" x="588" y="148" width="22" height="30" rx="2"/>
  <rect class="w4" x="612" y="148" width="22" height="30" rx="2"/>
  <rect class="w4" x="636" y="148" width="22" height="30" rx="2"/>
  <rect class="w4" x="660" y="148" width="22" height="30" rx="2"/>
  <text x="635" y="196" class="t2" text-anchor="middle">total</text>
  <path class="edge" d="M588 204V212H682V204"/>
  <text x="686" y="230" class="t2" text-anchor="end">only this segment is read</text>
</svg>
<figcaption>The same 16 values in two orders. Fetching one whole row is the mirror image: one contiguous read in the row store, four separate reads in the column store.</figcaption>
</figure>

| | Row store | Column store |
|---|---|---|
| Best at | Point lookups, short transactions | Scans and aggregates over few columns |
| Examples | PostgreSQL, MySQL, SQL Server rowstore | ClickHouse, DuckDB, Snowflake, BigQuery, Redshift, SQL Server columnstore indexes |
| File formats | Engine pages | Apache Parquet, ORC; table formats such as Apache Iceberg and Delta Lake layer transactions on top |

Hybrid designs such as PAX store column-wise *within* each page; Parquet's row groups follow the same idea.

## Write-Ahead Logging: Surviving Crashes

A crash can happen at any instant: after a transaction commits but before its dirty pages reach disk, or after some pages of an uncommitted transaction have already been written. **Write-ahead logging (WAL)** makes both cases recoverable with two rules:

1. **Write-ahead rule.** A log record describing a change must reach durable storage *before* the modified page does.
2. **Commit rule.** A transaction is committed only once all of its log records, including the commit record, are durable.

With these rules the engine can use the most efficient buffer policy — **steal** (a dirty page from an uncommitted transaction may be written out to free a frame) and **no-force** (committed pages need not be written at commit time) — because the log always holds enough information to redo committed changes that never reached the data files and undo uncommitted changes that did.

```mermaid
sequenceDiagram
    participant C as Client
    participant E as Engine
    participant B as Buffer pool
    participant L as WAL
    participant D as Data files
    C->>E: UPDATE ... 
    E->>L: append log record (LSN 1042) to WAL buffer
    E->>B: modify page in RAM, set page LSN = 1042
    C->>E: COMMIT
    E->>L: append commit record, fsync WAL
    L-->>E: durable
    E-->>C: COMMIT OK
    Note over B,D: Later, in the background
    B->>D: checkpointer / background writer flushes dirty page
```

The commit waits for one sequential `fsync` of the log, not for random writes of every modified page. **Group commit** amortizes that `fsync` across many concurrent transactions, which is why commit throughput scales well beyond the device's raw flush rate.

### Checkpoints

Without a bound, recovery would have to replay the log from the beginning of time. A **checkpoint** writes all dirty pages to the data files and records a checkpoint location in the log; recovery starts from the latest checkpoint and older log segments can be recycled or archived. Checkpoints are *fuzzy* in practice — the engine records which pages are dirty and flushes them gradually (PostgreSQL spreads the writes over `checkpoint_completion_target` of the interval) rather than freezing the database.

Checkpoint spacing is a trade-off: frequent checkpoints shorten recovery but write hot pages repeatedly and, in PostgreSQL, increase full-page-image volume; infrequent checkpoints do the opposite. PostgreSQL controls this with `checkpoint_timeout` and `max_wal_size`; InnoDB checkpoints continuously as its fixed-size redo log (`innodb_redo_log_capacity`) fills.

### Torn Pages

A database page (8–16 KB) is larger than the unit the storage device writes atomically (often 4 KB), so a crash mid-write can leave a **torn page**, half old and half new — which a change-only log record cannot repair. The engines solve this differently:

- **PostgreSQL** writes a **full-page image** into the WAL the first time a page is modified after each checkpoint (`full_page_writes = on`); recovery restores the image and then applies later records.
- **InnoDB** writes pages first to a **doublewrite buffer** and only then to their real location, so an intact copy always exists.
- Filesystems or devices with atomic 16 KB writes (for example some ZFS configurations, or cloud block storage offering torn-write protection) let operators disable these safeguards.

### Durability Knobs

| Setting | Effect | Risk if relaxed |
|---|---|---|
| PostgreSQL `synchronous_commit = off` | Commit returns before the WAL flush; a background writer flushes within about 3x `wal_writer_delay` | Last few hundred milliseconds of commits lost on crash; no corruption |
| MySQL `innodb_flush_log_at_trx_commit = 2` | Write the redo log to the OS on commit, `fsync` about once per second | Up to about one second of commits lost if the *OS* crashes |
| MySQL `sync_binlog = 1` | `fsync` the binary log on every commit | Needed so replicas and the binlog agree with InnoDB after a crash |
| `fsync = off` (PostgreSQL) | Never flush | Data corruption on power loss — test environments only |

Durability also depends on the storage stack honouring flushes. The 2018 "fsyncgate" discovery that Linux could silently drop dirty pages after a failed `fsync` led PostgreSQL (in its early-2019 minor releases) to treat an `fsync` failure as fatal (PANIC and recover from the WAL) rather than retry.

### Crash Recovery (ARIES)

Most disk-based engines follow the recovery scheme of **ARIES** (Mohan et al., 1992). After a crash it runs three passes over the log:

<figure class="fig">
<svg viewBox="0 0 720 304" role="img" aria-label="Timeline of log sequence numbers with three transactions, a checkpoint at 120 and a crash at 200, and the span of the log each recovery pass reads.">
  <defs><marker id="ar-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="axis" d="M90.0 170H646.2"/>
  <path class="axis" d="M90 166V174"/>
  <text x="90" y="190" class="t2" text-anchor="middle">100</text>
  <path class="axis" d="M198 166V174"/>
  <text x="198" y="190" class="t2" text-anchor="middle">120</text>
  <path class="axis" d="M306 166V174"/>
  <text x="306" y="190" class="t2" text-anchor="middle">140</text>
  <path class="axis" d="M414 166V174"/>
  <text x="414" y="190" class="t2" text-anchor="middle">160</text>
  <path class="axis" d="M522 166V174"/>
  <text x="522" y="190" class="t2" text-anchor="middle">180</text>
  <path class="axis" d="M630 166V174"/>
  <text x="630" y="190" class="t2" text-anchor="middle">200</text>
  <text x="8" y="190" class="t2">LSN</text>
  <rect class="w1" x="111.6" y="40" width="248.4" height="22" rx="3"/>
  <text x="8" y="56" class="th">T1</text>
  <text x="352" y="56" class="t2" text-anchor="end">COMMIT</text>
  <rect class="w1" x="262.8" y="75" width="248.4" height="22" rx="3"/>
  <text x="8" y="91" class="th">T2</text>
  <text x="503.2" y="91" class="t2" text-anchor="end">COMMIT</text>
  <rect class="w2" x="327.6" y="110" width="302.4" height="22" rx="3"/>
  <text x="8" y="126" class="th">T3</text>
  <text x="622" y="126" class="t2" text-anchor="end">no commit record</text>
  <path class="edge dash" d="M198 26V170"/>
  <text x="198" y="18" class="t2" text-anchor="middle">checkpoint</text>
  <path class="s2" d="M630 26V174"/>
  <text x="630" y="18" class="th" text-anchor="middle">crash</text>
  <path class="edge" d="M154.8 136V166" marker-end="url(#ar-a)"/>
  <text x="154.8" y="130" class="t2" text-anchor="middle">page P dirtied</text>
  <text x="8" y="227" class="th">1 Analysis</text>
  <path class="s1" d="M198 222H628" marker-end="url(#ar-a)"/>
  <text x="454" y="215" class="t2" text-anchor="middle">reads from the checkpoint</text>
  <text x="8" y="261" class="th">2 Redo</text>
  <path class="s3" d="M154.8 256H628" marker-end="url(#ar-a)"/>
  <text x="454" y="249" class="t2" text-anchor="middle">starts at the oldest change not yet on disk</text>
  <text x="8" y="295" class="th">3 Undo</text>
  <path class="s2" d="M630 290H329.6" marker-end="url(#ar-a)"/>
  <text x="454" y="283" class="t2" text-anchor="middle">only T3, newest change first</text>
</svg>
<figcaption>T1 and T2 committed, so their changes must survive even if no data page was written. T3 had not, so its changes must vanish even if some pages were. Redo can start before the checkpoint: page P was dirtied at LSN 112 and was still only in memory at 120.</figcaption>
</figure>

1. **Analysis** scans forward from the checkpoint to determine which transactions were active at the crash and which pages might be dirty.
2. **Redo** *repeats history*: it reapplies every logged change — committed or not — to any page whose on-disk LSN shows it has not seen that change yet. After redo the database is exactly as it was at the instant of the crash.
3. **Undo** rolls back the transactions that never committed, writing **compensation log records (CLRs)** as it goes so that a crash during recovery never undoes the same change twice.

```python
def recover(log, pages):
    # 1. Analysis
    # Start from the tables saved in the checkpoint: a page dirtied before it
    # may still have been only in memory when the crash came.
    active, dirty = log.checkpoint_tables()
    for rec in log.scan_from(log.last_checkpoint()):
        if rec.kind == "commit" or rec.kind == "end":
            active.pop(rec.txid, None)
        else:
            active[rec.txid] = rec.lsn                   # last LSN per open txn
            if rec.page_id is not None:
                dirty.setdefault(rec.page_id, rec.lsn)   # first LSN that dirtied it

    # 2. Redo: repeat history for every change, committed or not
    start = min(dirty.values(), default=None)
    for rec in log.scan_from(start):
        if rec.is_update() and pages[rec.page_id].lsn < rec.lsn:
            pages[rec.page_id].apply(rec.redo)
            pages[rec.page_id].lsn = rec.lsn

    # 3. Undo: roll back losers, newest first, logging compensation records
    for rec in log.scan_backward(txids=active.keys()):
        if rec.is_update():
            pages[rec.page_id].apply(rec.undo)
            log.append_clr(rec)
```

The engines above adapt the scheme to their concurrency control. **InnoDB** replays its redo log and then rolls back incomplete transactions using undo logs, as ARIES describes. **PostgreSQL** needs only redo: because MVCC never overwrites a row in place, an uncommitted transaction's new tuple versions are simply invisible once the transaction is marked as aborted in the commit log (`pg_xact`), and `VACUUM` removes them later. **SQL Server's** Accelerated Database Recovery uses its persistent version store to make undo effectively instant regardless of transaction size.

Small working versions of a slotted page, buffer pool, B+ tree and LSM tree, without a log or concurrency, are in [`storage_engines.py`](../../../code-examples/technology/database-design/storage_engines.py).

## Partitioning

Large tables can be split into **partitions** — separate physical tables that share one logical definition. Queries that filter on the partition key touch only the relevant partitions (*partition pruning*), each partition has its own smaller indexes, and old data can be removed by dropping a partition instead of running a massive `DELETE` that bloats the table.

```sql
CREATE TABLE events (
    event_id    bigint GENERATED ALWAYS AS IDENTITY,
    occurred_at timestamptz NOT NULL,
    payload     jsonb,
    PRIMARY KEY (event_id, occurred_at)          -- PK must include the partition key
) PARTITION BY RANGE (occurred_at);

CREATE TABLE events_2026_09 PARTITION OF events
    FOR VALUES FROM ('2026-09-01') TO ('2026-10-01');
-- ... one partition per month

-- Retention: detach without blocking queries on the parent, then drop
ALTER TABLE events DETACH PARTITION events_2026_03 CONCURRENTLY;
DROP TABLE events_2026_03;
```

Partitioning helps with data lifecycle and with queries that naturally filter on the key (time ranges, tenants). It does not speed up queries that ignore the key — those must now visit every partition — so it is a layout decision, not a general performance fix. Tools such as `pg_partman` automate creating future partitions. Partitioning across machines (sharding) is covered in [Distributed Databases & NoSQL](distributed-and-nosql.html).

## From the Log to Backups and Replicas

The write-ahead log is not only a recovery mechanism; it is the backbone of the features that copy a database elsewhere:

- **Physical backups and point-in-time recovery** take a copy of the data files (a *base backup*) and archive every WAL segment after it. Restoring means copying the base backup and replaying the log to any chosen moment — crash recovery run deliberately. PostgreSQL 17 added **incremental** base backups (`pg_basebackup --incremental`, reassembled with `pg_combinebackup`), driven by WAL summaries. Procedures are in [Operations & Monitoring](operations-and-monitoring.html#point-in-time-recovery-pitr).
- **Streaming replication** ships the same log records to standbys, which stay in continuous recovery; **logical decoding** turns them into row-level change events for logical replication and change data capture. See [Replication & Consensus](replication-and-consensus.html).
- **Disaggregated storage** takes the idea furthest: in Amazon Aurora and Neon, compute nodes send only log records to a replicated storage tier, which materializes pages from the log on demand — "the log is the database".

## See also

- [Transactions & Concurrency](transactions-and-concurrency.html) — MVCC and locking, the other half of how the engine keeps data consistent.
- [Indexing & Query Execution](indexing-and-queries.html) — index types, the planner, and memory and lock internals.
- [Operations & Monitoring](operations-and-monitoring.html) — backups, PITR, VACUUM, connection pooling, slow-query diagnosis, and tuning.
- [Replication & Consensus](replication-and-consensus.html) — streaming the WAL to other machines.
