---
layout: docs
title: "Database Design: Operations & Monitoring"
description: "Running a production PostgreSQL database: backups you can restore, vacuum, connection pooling, monitoring, capacity and incidents."
permalink: /docs/technology/database-design/operations-and-monitoring.html
---

Most database outages are not exotic. A backup turns out not to restore, a forgotten transaction stops vacuum until the disk fills, a deploy opens ten times too many connections, or one query plan changes overnight. This page covers the routine work that prevents those, the statistics that reveal them early, and what to do when one happens anyway.

Examples use PostgreSQL. The current major version is 19, released in November 2026, and features specific to a version are marked. The principles (RPO and RTO, log shipping, saturation, pool sizing) carry over to MySQL, SQL Server and managed services. How the write-ahead log (WAL), buffer pool and checkpoints work is in [Storage Engines & Recovery](storage-internals.html).

## Backup and Restore

### RPO and RTO

Two business requirements frame every backup decision:

- **Recovery point objective (RPO)** — how much data, measured in time, may be lost.
- **Recovery time objective (RTO)** — how long the service may be down while recovering.

$$
\text{RPO} = t_{\text{failure}} - t_{\text{last recoverable state}},
\qquad
\text{RTO} = t_{\text{service restored}} - t_{\text{failure}}
$$

<figure class="fig">
<svg viewBox="0 0 720 156" role="img" aria-label="Timeline with the last recoverable state, the failure, and the moment service is restored; the first gap is data loss, the second is downtime.">
  <defs><marker id="rp-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="axis" d="M20 110H700" marker-end="url(#rp-a)"/>
  <text x="700" y="98" class="t2" text-anchor="end">time</text>
  <path class="axis" d="M60 100V120"/>
  <text x="60" y="140" class="t2" text-anchor="middle">backup</text>
  <path class="axis" d="M170 100V120"/>
  <text x="170" y="140" class="t2" text-anchor="middle">backup</text>
  <path class="axis" d="M280 100V120"/>
  <text x="280" y="140" class="t2" text-anchor="middle">last recoverable</text>
  <path class="axis" d="M470 100V120"/>
  <text x="470" y="140" class="th" text-anchor="middle">failure</text>
  <path class="axis" d="M630 100V120"/>
  <text x="630" y="140" class="t2" text-anchor="middle">service restored</text>
  <rect class="w2" x="280" y="70" width="190" height="30" rx="4"/>
  <text x="375" y="90" class="t2" text-anchor="middle">lost writes</text>
  <rect class="w1" x="470" y="70" width="160" height="30" rx="4"/>
  <text x="550" y="90" class="t2" text-anchor="middle">downtime</text>
  <text x="375" y="56" class="th" text-anchor="middle">RPO bounds this</text>
  <text x="550" y="56" class="th" text-anchor="middle">RTO bounds this</text>
  <text x="375" y="24" class="t2" text-anchor="middle">shrink with WAL archiving, replicas</text>
  <text x="565" y="24" class="t2" text-anchor="middle">shrink with standbys, drills</text>
</svg>
<figcaption>The two objectives are independent. A synchronous standby shrinks both but copies a bad <code>DELETE</code> faithfully; an archive of the log shrinks the left gap for human error too, at the price of a longer right one.</figcaption>
</figure>

Design the strategy backwards from the RPO and RTO the business actually requires. Typical options:

| Strategy | Typical RPO | Typical RTO | Protects against |
|---|---|---|---|
| Nightly logical dump | Up to 24 h | Hours (reload + index builds) | Loss of the whole server; single-table mistakes |
| Base backup + continuous WAL archiving (PITR) | Seconds to minutes | Restore time + WAL replay | Hardware loss *and* human error (bad `DELETE`, bad migration) |
| Asynchronous streaming replica | Seconds (replication lag) | Seconds to minutes (promotion) | Server or zone failure — **not** human error, which replicates instantly |
| Synchronous replica | Zero for committed transactions | Seconds to minutes | Server or zone failure, with a commit-latency cost |

Replication is not a backup: a `DROP TABLE` reaches every replica within milliseconds. A credible design combines a replica (for RTO) with PITR-capable backups (for RPO against mistakes).

### Logical vs. physical backups

| Aspect | Logical (`pg_dump`) | Physical (`pg_basebackup`, pgBackRest, ...) |
|---|---|---|
| Content | SQL / `COPY` data plus DDL | Copy of the cluster's data files |
| Granularity | Table, schema, or database | Whole cluster |
| Portability | Across major versions and architectures | Same major version and platform |
| Restore speed | Slow: reloads rows, rebuilds indexes | Fast: copy files, replay WAL |
| Point-in-time recovery | No | Yes, with WAL archiving |
| Best for | Small databases, migrations, extracting one table | Production disaster recovery and PITR |

```bash
# Logical: use the custom (-Fc) or directory (-Fd) format so restores can be
# selective and parallel. Directory format also allows parallel dumps (-j).
pg_dump -Fd -j 4 -d mydb -f /backups/mydb.dir
pg_restore -d mydb_new -j 4 /backups/mydb.dir
pg_restore -d mydb_new -t orders /backups/mydb.dir     # one table only

# Physical: a consistent copy of the whole cluster, with the WAL needed to
# make it consistent (-X stream) and a backup manifest for verification.
pg_basebackup -D /backups/base_full -X stream -c fast -P
pg_verifybackup /backups/base_full
```

**Incremental backups (PostgreSQL 17+).** With `summarize_wal = on`, the server tracks which blocks changed, and `pg_basebackup --incremental` copies only those relative to an earlier backup's manifest. An incremental backup is not restorable by itself; `pg_combinebackup` reconstructs a full data directory from the chain:

```bash
pg_basebackup -D /backups/incr_mon -X stream \
    --incremental=/backups/base_full/backup_manifest
pg_combinebackup /backups/base_full /backups/incr_mon -o /restore/pgdata
```

For production, most teams use a dedicated backup tool rather than scripting these primitives. **pgBackRest**, **Barman**, and **WAL-G** handle parallel and incremental backups, compression, encryption, object-storage targets, retention, WAL archiving, and verified restores. (pgBackRest was archived by its sole maintainer in April 2026 and revived the following month with several sponsors; releases have been regular since. It is a reminder to know who maintains your restore path.) Managed services (Amazon RDS/Aurora, Cloud SQL, Azure Database for PostgreSQL) provide automated backups with PITR inside a retention window; check that window against your RPO, and remember that snapshots in the same account share its blast radius.

**Test restores.** Most "we had backups" outages are really "we had backup files that turned out to be empty, truncated, or unrestorable." Automate a periodic restore into a scratch instance, run `pg_verifybackup` or the tool's verify command, and run a smoke test (row counts, checksums on critical tables, a representative query). The measured duration is your real RTO.

### Point-in-time recovery (PITR)

A base backup alone restores the cluster to the moment the backup finished. **Point-in-time recovery** restores a base backup and then replays archived WAL forward to a chosen target — typically the instant before a destructive statement or a bad deployment.

<figure class="fig">
<svg viewBox="0 0 720 178" role="img" aria-label="Point-in-time recovery: base backup, WAL replayed up to a target just before a DROP TABLE, then a new timeline branching off.">
  <defs><marker id="pt-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text x="8" y="65" class="th">timeline 1</text>
  <path class="s1" d="M110 60H690"/>
  <rect class="f1" x="110" y="44" width="14" height="32" rx="2"/>
  <text x="110" y="34" class="t2">base backup, Sun 02:00</text>
  <rect class="w1" x="138" y="50" width="42" height="20" rx="2"/>
  <rect class="w1" x="184" y="50" width="42" height="20" rx="2"/>
  <rect class="w1" x="230" y="50" width="42" height="20" rx="2"/>
  <rect class="w1" x="276" y="50" width="42" height="20" rx="2"/>
  <rect class="w1" x="322" y="50" width="42" height="20" rx="2"/>
  <rect class="w1" x="368" y="50" width="42" height="20" rx="2"/>
  <rect class="w1" x="414" y="50" width="42" height="20" rx="2"/>
  <text x="200" y="92" class="t2">archived WAL segments, replayed in order</text>
  <path class="edge dash" d="M462 40V80"/>
  <text x="470" y="34" class="th">target, Mon 14:31:59</text>
  <path class="s2" d="M520 48L532 72M532 48L520 72"/>
  <text x="540" y="92" class="t2">DROP TABLE, Mon 14:32:07</text>
  <path class="s3" d="M462 80C462 130 470 146 500 146H686" marker-end="url(#pt-a)"/>
  <text x="8" y="150" class="th">timeline 2</text>
  <text x="505" y="136" class="t2">new history after promotion</text>
  <text x="110" y="150" class="t2">timeline 1 stays in the archive, so a wrong</text>
  <text x="110" y="167" class="t2">target can be corrected by trying again</text>
</svg>
<figcaption>Recovery replays the log up to the target and stops, 8 seconds before the mistake. Promoting the server there starts a new timeline.</figcaption>
</figure>

The mechanism is the same WAL replay used for [crash recovery](storage-internals.html#write-ahead-logging-surviving-crashes), stopped early at a time, LSN, transaction ID, or named restore point.

```ini
# postgresql.conf on the primary - continuous archiving
wal_level = replica
archive_mode = on
# Prefer a backup tool's archive command, e.g.:
archive_command = 'pgbackrest --stanza=main archive-push %p'
# The documentation's "test ! -f dest && cp %p dest" example is for
# illustration: plain cp does not fsync, so a crash can lose archived WAL.
```

```ini
# postgresql.conf (or postgresql.auto.conf) on the recovery instance
restore_command = 'pgbackrest --stanza=main archive-get %f "%p"'
recovery_target_time = '2026-12-14 14:31:59+00'
recovery_target_action = 'promote'    # default is 'pause', to inspect first
```

```bash
# Restore the base backup into the data directory, then request
# archive recovery by creating recovery.signal (PostgreSQL 12+).
touch "$PGDATA/recovery.signal"
pg_ctl -D "$PGDATA" start
```

Targets can be `recovery_target_time`, `recovery_target_lsn`, `recovery_target_xid`, or `recovery_target_name`. Creating a named restore point before risky work gives a labeled rollback line:

```sql
SELECT pg_create_restore_point('before-orders-migration');
```

Recovering to a point in time creates a new **timeline**; the old history remains in the archive, so a second attempt with a different target is possible if the first was wrong. Restore into a separate instance when the goal is to recover a few rows, and copy them back, rather than rewinding the whole production cluster.

### Disaster recovery

Backups protect against data loss; **disaster recovery (DR)** protects against losing a whole site, account, or region — including to ransomware or a compromised administrator.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 224" role="img" aria-label="Primary replicating to a standby in another zone and one in another region, and archiving WAL and backups to object storage in a separate account.">
  <defs><marker id="dr-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="10" y="10" width="330" height="120" rx="4"/>
  <text x="22" y="32" class="th">Region A</text>
  <rect class="hot" x="26" y="50" width="120" height="60" rx="4"/>
  <text x="86" y="85" class="th" text-anchor="middle">primary</text>
  <rect class="w1" x="204" y="50" width="120" height="60" rx="4"/>
  <text x="264" y="76" class="th" text-anchor="middle">standby</text>
  <text x="264" y="95" class="t2" text-anchor="middle">another zone</text>
  <rect class="box" x="440" y="10" width="270" height="72" rx="4"/>
  <text x="452" y="32" class="th">Region B</text>
  <rect class="w1" x="576" y="22" width="124" height="48" rx="4"/>
  <text x="638" y="51" class="th" text-anchor="middle">async standby</text>
  <rect class="box" x="440" y="102" width="270" height="92" rx="4"/>
  <text x="452" y="124" class="th">Separate account</text>
  <rect class="w3" x="576" y="114" width="124" height="68" rx="4"/>
  <text x="638" y="136" class="th" text-anchor="middle">object storage</text>
  <text x="638" y="154" class="t2" text-anchor="middle">WAL + backups</text>
  <text x="638" y="171" class="t2" text-anchor="middle">locked, versioned</text>
  <path class="edge" d="M146 80H202" marker-end="url(#dr-a)"/>
  <path class="edge" d="M110 50V42H574" marker-end="url(#dr-a)"/>
  <path class="edge" d="M86 110V160H574" marker-end="url(#dr-a)"/>
  <text x="390" y="34" class="t2" text-anchor="middle">replication</text>
  <text x="320" y="152" class="t2" text-anchor="middle">archive</text>
  <text x="12" y="214" class="t2">zone failure: fail over in A</text>
  <text x="230" y="214" class="t2">region failure: promote B</text>
  <text x="424" y="214" class="t2">stolen credentials, bad DELETE: restore</text>
</svg>
<figcaption>Each copy answers a different disaster. The standbys share the primary's mistakes and its administrators; only the archive in the separate account does not.</figcaption>
</figure>

1. **Geographic redundancy.** A standby in another availability zone covers hardware and zone failures; one in another region covers regional outages. Promotion and failover mechanics are covered in [Replication & Consensus](replication-and-consensus.html).
2. **Immutable, isolated copies.** Backups in the same cloud account as the database can be deleted by the same stolen credentials. Write them to object storage with versioning and object lock (WORM retention) in a separate account.
3. **The 3-2-1 rule.** Three copies of the data, on two different kinds of storage, one of them offsite. Many teams extend it to 3-2-1-1-0: one copy immutable or offline, and zero errors in verified restores.

Exercise the plan with regular **failover drills**: promote the standby, point a copy of the application at it, verify, and record how long it took and what broke.

## Maintenance: VACUUM, ANALYZE, and Autovacuum

PostgreSQL's MVCC (see [Transactions & Concurrency](transactions-and-concurrency.html)) never overwrites a row in place. An `UPDATE` writes a new row version and marks the old one dead; a `DELETE` only marks the row dead. Dead versions must remain until no running transaction can still see them.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 176" role="img" aria-label="A heap page before an update, after it with one dead and one live version, and after VACUUM with the dead slot free.">
  <defs><marker id="hp-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text x="110" y="20" class="th" text-anchor="middle">before the UPDATE</text>
  <rect class="box" x="10" y="32" width="200" height="112" rx="4"/>
  <rect class="w1" x="18" y="40" width="184" height="28" rx="3"/>
  <text x="110" y="59" class="tm" text-anchor="middle">id 7, balance 100</text>
  <rect class="w1" x="18" y="74" width="184" height="28" rx="3"/>
  <text x="110" y="93" class="tm" text-anchor="middle">id 8, balance 40</text>
  <rect class="box" x="18" y="108" width="184" height="28" rx="3"/>
  <text x="110" y="127" class="tm" text-anchor="middle">free</text>
  <text x="360" y="20" class="th" text-anchor="middle">after it commits</text>
  <rect class="box" x="260" y="32" width="200" height="112" rx="4"/>
  <rect class="w2" x="268" y="40" width="184" height="28" rx="3"/>
  <text x="360" y="59" class="tm" text-anchor="middle">id 7, balance 100</text>
  <rect class="w1" x="268" y="74" width="184" height="28" rx="3"/>
  <text x="360" y="93" class="tm" text-anchor="middle">id 8, balance 40</text>
  <rect class="w1" x="268" y="108" width="184" height="28" rx="3"/>
  <text x="360" y="127" class="tm" text-anchor="middle">id 7, balance 90</text>
  <text x="610" y="20" class="th" text-anchor="middle">after VACUUM</text>
  <rect class="box" x="510" y="32" width="200" height="112" rx="4"/>
  <rect class="box" x="518" y="40" width="184" height="28" rx="3"/>
  <text x="610" y="59" class="tm" text-anchor="middle">free, reusable</text>
  <rect class="w1" x="518" y="74" width="184" height="28" rx="3"/>
  <text x="610" y="93" class="tm" text-anchor="middle">id 8, balance 40</text>
  <rect class="w1" x="518" y="108" width="184" height="28" rx="3"/>
  <text x="610" y="127" class="tm" text-anchor="middle">id 7, balance 90</text>
  <path class="edge" d="M212 88H256" marker-end="url(#hp-a)"/>
  <path class="edge" d="M462 88H506" marker-end="url(#hp-a)"/>
  <text x="360" y="166" class="t2" text-anchor="middle">dead, but an older snapshot may need it</text>
  <text x="610" y="166" class="t2" text-anchor="middle">file size unchanged</text>
</svg>
<figcaption><code>UPDATE accounts SET balance = 90 WHERE id = 7</code> as the heap sees it. VACUUM makes the space reusable; it does not give it back to the operating system.</figcaption>
</figure>

Once no snapshot needs them (they are older than the **xmin horizon**, the oldest transaction any session or replication slot still depends on), dead tuples are **bloat**: they waste space, slow sequential scans, and inflate indexes.

### What VACUUM and ANALYZE do

```sql
VACUUM (VERBOSE) orders;   -- reclaim dead tuples for reuse; update the visibility map
ANALYZE orders;            -- refresh planner statistics (row counts, distributions)
VACUUM (ANALYZE) orders;   -- both

-- Rewrite the table compactly and return space to the OS.
REPACK (CONCURRENTLY) orders;   -- PostgreSQL 19+: exclusive lock only for the final swap
VACUUM FULL orders;             -- any version: no reads or writes until it finishes
```

On versions before 19, the `pg_repack` and `pg_squeeze` extensions do the online rewrite. All of these need free disk space for a second copy of the table and its indexes.

Ordinary `VACUUM` does not shrink files (except for empty pages at the end), but freed space is reused by later inserts and updates. Stale statistics are a leading cause of sudden plan changes, so `ANALYZE` matters as much as the space reclamation. After a major-version upgrade, run `vacuumdb --all --analyze-in-stages` unless the upgrade carried statistics over (PostgreSQL 18's `pg_upgrade` does, except for extended statistics).

### Freezing and transaction-ID wraparound

PostgreSQL transaction IDs are 32-bit and compared modulo $2^{32}$, so each transaction can only distinguish about two billion older IDs from newer ones. VACUUM **freezes** old rows — marks them as visible to everyone — so they remain valid as the counter wraps. If freezing falls far enough behind, PostgreSQL first runs an emergency "failsafe" vacuum (`vacuum_failsafe_age`, default 1.6 billion) and, as a last resort, stops assigning new transaction IDs, which takes the database effectively read-only until a manual VACUUM completes. PostgreSQL 19 starts logging warnings with 100 million IDs left (40 million before). At a steady 5,000 write transactions per second, two billion IDs last about 4.6 days, so freezing has to keep pace on busy systems. It normally does; the job of monitoring is to notice when something stops it:

```sql
-- Databases and tables closest to wraparound (alert well before ~1 billion)
SELECT datname, age(datfrozenxid) AS xid_age
FROM pg_database ORDER BY xid_age DESC;

SELECT c.oid::regclass AS table, age(c.relfrozenxid) AS xid_age
FROM pg_class c
WHERE c.relkind IN ('r', 'm', 't')
ORDER BY xid_age DESC
LIMIT 10;
```

PostgreSQL 18 adds **eager freezing**: regular vacuums opportunistically freeze all-visible pages (tuned by `vacuum_max_eager_freeze_failure_rate`), spreading out the work that previously arrived as a large anti-wraparound vacuum on big, insert-mostly tables.

### Autovacuum

The **autovacuum** launcher starts workers that vacuum and analyze each table when enough of it has changed. For dead tuples, a table qualifies when

$$
n_{\text{dead}} > \min\left(\theta_{\text{base}} + s \cdot n_{\text{tuples}},\ \theta_{\max}\right)
$$

where $\theta_{\text{base}}$ is `autovacuum_vacuum_threshold` (default 50), $s$ is `autovacuum_vacuum_scale_factor` (default 0.2), and $\theta_{\max}$ is `autovacuum_vacuum_max_threshold` (PostgreSQL 18+, default 100 million). Inserts have a parallel trigger (`autovacuum_vacuum_insert_threshold` and `..._insert_scale_factor`, PostgreSQL 13+) so append-only tables still get vacuumed and frozen.

<figure class="fig">
<svg viewBox="0 0 720 316" role="img" aria-label="Log-log plot of the dead rows needed to trigger autovacuum against table size for scale factors 0.2 and 0.01, with and without the 100 million cap.">
  <path class="grid" d="M80.0 30V270"/>
  <text x="80" y="288" class="t2" text-anchor="middle">1 thousand</text>
  <path class="grid" d="M154.3 30V270"/>
  <path class="grid" d="M228.6 30V270"/>
  <path class="grid" d="M302.9 30V270"/>
  <text x="302.857" y="288" class="t2" text-anchor="middle">1 million</text>
  <path class="grid" d="M377.1 30V270"/>
  <path class="grid" d="M451.4 30V270"/>
  <path class="grid" d="M525.7 30V270"/>
  <text x="525.714" y="288" class="t2" text-anchor="middle">1 billion</text>
  <path class="grid" d="M600.0 30V270"/>
  <path class="grid" d="M80 242.1H600"/>
  <path class="grid" d="M80 214.2H600"/>
  <text x="74" y="218.186" class="t2" text-anchor="end">1k</text>
  <path class="grid" d="M80 186.3H600"/>
  <path class="grid" d="M80 158.4H600"/>
  <path class="grid" d="M80 130.5H600"/>
  <text x="74" y="134.465" class="t2" text-anchor="end">1M</text>
  <path class="grid" d="M80 102.6H600"/>
  <path class="grid" d="M80 74.7H600"/>
  <path class="grid" d="M80 46.7H600"/>
  <text x="74" y="50.7442" class="t2" text-anchor="end">1B</text>
  <path class="axis" d="M80 30V270H600"/>
  <path class="s1 dash" d="M80.0 231.0L87.4 228.7L94.9 226.3L102.3 223.9L109.7 221.4L117.1 218.8L124.6 216.2L132.0 213.6L139.4 210.9L146.9 208.2L154.3 205.5L161.7 202.8L169.1 200.0L176.6 197.3L184.0 194.5L191.4 191.7L198.9 189.0L206.3 186.2L213.7 183.4L221.1 180.6L228.6 177.8L236.0 175.1L243.4 172.3L250.9 169.5L258.3 166.7L265.7 163.9L273.1 161.1L280.6 158.3L288.0 155.5L295.4 152.8L302.9 150.0L310.3 147.2L317.7 144.4L325.1 141.6L332.6 138.8L340.0 136.0L347.4 133.2L354.9 130.4L362.3 127.6L369.7 124.9L377.1 122.1L384.6 119.3L392.0 116.5L399.4 113.7L406.9 110.9L414.3 108.1L421.7 105.3L429.1 102.5L436.6 99.7L444.0 96.9L451.4 94.2L458.9 91.4L466.3 88.6L473.7 85.8L481.1 83.0L488.6 80.2L496.0 77.4L503.4 74.6L510.9 71.8L518.3 69.0L525.7 66.3L533.1 63.5L540.6 60.7L548.0 57.9L555.4 55.1L562.9 52.3L570.3 49.5L577.7 46.7L585.1 43.9L592.6 41.1L600.0 38.3"/>
  <path class="s1" d="M80.0 231.0L87.4 228.7L94.9 226.3L102.3 223.9L109.7 221.4L117.1 218.8L124.6 216.2L132.0 213.6L139.4 210.9L146.9 208.2L154.3 205.5L161.7 202.8L169.1 200.0L176.6 197.3L184.0 194.5L191.4 191.7L198.9 189.0L206.3 186.2L213.7 183.4L221.1 180.6L228.6 177.8L236.0 175.1L243.4 172.3L250.9 169.5L258.3 166.7L265.7 163.9L273.1 161.1L280.6 158.3L288.0 155.5L295.4 152.8L302.9 150.0L310.3 147.2L317.7 144.4L325.1 141.6L332.6 138.8L340.0 136.0L347.4 133.2L354.9 130.4L362.3 127.6L369.7 124.9L377.1 122.1L384.6 119.3L392.0 116.5L399.4 113.7L406.9 110.9L414.3 108.1L421.7 105.3L429.1 102.5L436.6 99.7L444.0 96.9L451.4 94.2L458.9 91.4L466.3 88.6L473.7 85.8L481.1 83.0L488.6 80.2L496.0 77.4L503.4 74.7L510.9 74.7L518.3 74.7L525.7 74.7L533.1 74.7L540.6 74.7L548.0 74.7L555.4 74.7L562.9 74.7L570.3 74.7L577.7 74.7L585.1 74.7L592.6 74.7L600.0 74.7"/>
  <path class="s2" d="M80.0 248.3L87.4 247.8L94.9 247.2L102.3 246.4L109.7 245.6L117.1 244.6L124.6 243.4L132.0 242.1L139.4 240.6L146.9 239.0L154.3 237.2L161.7 235.2L169.1 233.2L176.6 231.0L184.0 228.7L191.4 226.4L198.9 223.9L206.3 221.4L213.7 218.8L221.1 216.2L228.6 213.6L236.0 210.9L243.4 208.2L250.9 205.5L258.3 202.8L265.7 200.0L273.1 197.3L280.6 194.5L288.0 191.8L295.4 189.0L302.9 186.2L310.3 183.4L317.7 180.7L325.1 177.9L332.6 175.1L340.0 172.3L347.4 169.5L354.9 166.7L362.3 163.9L369.7 161.2L377.1 158.4L384.6 155.6L392.0 152.8L399.4 150.0L406.9 147.2L414.3 144.4L421.7 141.6L429.1 138.8L436.6 136.0L444.0 133.3L451.4 130.5L458.9 127.7L466.3 124.9L473.7 122.1L481.1 119.3L488.6 116.5L496.0 113.7L503.4 110.9L510.9 108.1L518.3 105.3L525.7 102.6L533.1 99.8L540.6 97.0L548.0 94.2L555.4 91.4L562.9 88.6L570.3 85.8L577.7 83.0L585.1 80.2L592.6 77.4L600.0 74.7"/>
  <text x="340" y="306" class="t2" text-anchor="middle">rows in the table</text>
  <text x="10" y="18" class="t2">dead rows needed to trigger autovacuum</text>
  <text x="606" y="42.3433" class="t2">no cap (≤ 17)</text>
  <text x="606" y="78.6512" class="t2">100M cap (18+)</text>
  <text x="330.3" y="128.656" class="t2" text-anchor="end">scale factor 0.2</text>
  <text x="387.143" y="170.372" class="t2">scale factor 0.01</text>
</svg>
<figcaption>Computed from the formula above. At one billion rows the old default waits for 200 million dead rows, the PostgreSQL 18 cap for 100 million, and a per-table scale factor of 0.01 for 10 million.</figcaption>
</figure>

A 20% scale factor suits small tables and is far too lazy for large, hot ones: before PostgreSQL 18, a billion-row table accumulated 200 million dead tuples before autovacuum started, and the new cap only halves that. Tune large tables individually:

```sql
-- Vacuum after ~1% churn and analyze after ~0.5% on a large, hot table
ALTER TABLE orders SET (
    autovacuum_vacuum_scale_factor  = 0.01,
    autovacuum_analyze_scale_factor = 0.005
);

-- Tables with the most dead tuples, and when they were last vacuumed
SELECT relname,
       n_live_tup,
       n_dead_tup,
       round(100.0 * n_dead_tup / nullif(n_live_tup + n_dead_tup, 0), 1) AS dead_pct,
       last_autovacuum,
       autovacuum_count
FROM pg_stat_user_tables
ORDER BY n_dead_tup DESC
LIMIT 20;

-- What autovacuum is doing right now
SELECT p.pid, p.relid::regclass AS table, p.phase,
       p.heap_blks_scanned, p.heap_blks_total
FROM pg_stat_progress_vacuum p;
```

When autovacuum cannot keep up, check in this order:

1. **Something is pinning the xmin horizon**, so VACUUM runs but cannot remove anything: a long-running or `idle in transaction` session (`pg_stat_activity.backend_xmin`), an inactive replication slot (`pg_replication_slots`), a forgotten prepared transaction (`pg_prepared_xacts`), or a standby with `hot_standby_feedback = on` running long queries. PostgreSQL 18's `idle_replication_slot_timeout` can invalidate abandoned slots automatically.
2. **Too few workers.** `autovacuum_max_workers` defaults to 3; since PostgreSQL 18 it can be raised at runtime up to `autovacuum_worker_slots`. PostgreSQL 19 also lets a worker process one table's indexes in parallel (`autovacuum_max_parallel_workers`, off by default), orders tables by a priority score, and shows the scores in `pg_stat_autovacuum_scores`.
3. **Too much throttling.** Cost-based delay (`autovacuum_vacuum_cost_delay`, default 2 ms, and `autovacuum_vacuum_cost_limit`) limits I/O. The default budget of 200 cost units per 2 ms pause, at 2 units per page read, allows at most about 400 MB/s of reads, but at 20 units per page dirtied only about 40 MB/s of writes, shared by all workers. On fast SSDs the limit can usually be raised substantially.
4. **Memory.** `maintenance_work_mem` / `autovacuum_work_mem` bound how many dead tuple IDs one pass can track. PostgreSQL 17's new dead-tuple storage uses far less memory and removed the previous 1 GB cap, so each pass does more work.

## Connection Pooling

Each PostgreSQL connection is a separate server process with its own memory. A few hundred connections are fine; thousands, most of them idle, waste memory, raise contention on shared structures, and slow snapshot acquisition. Web applications, autoscaled services, and serverless functions routinely try to open that many. A **connection pooler** multiplexes many client connections onto a small, stable set of server connections.

```mermaid
flowchart LR
    subgraph Clients["Thousands of client connections"]
        A1[app instance]
        A2[app instance]
        A3[app instance]
        A4[serverless fn]
    end
    PB["PgBouncer<br/>pool_mode = transaction"]
    subgraph Server["PostgreSQL: ~20 backends"]
        S1[backend]
        S2[backend]
        S3[backend]
    end
    A1 --> PB
    A2 --> PB
    A3 --> PB
    A4 --> PB
    PB --> S1
    PB --> S2
    PB --> S3
```

**PgBouncer** is the standard lightweight pooler (current release line 1.26; it had several security releases in 2026, so keep it patched). Its central setting is the pool mode:

| Mode | Server connection returns to the pool | Notes |
|---|---|---|
| `session` | When the client disconnects | Full compatibility; little multiplexing |
| `transaction` | At the end of each transaction | The usual choice for web and service workloads |
| `statement` | After each statement | Multi-statement transactions are forbidden |

```ini
; pgbouncer.ini
[databases]
mydb = host=10.0.0.5 port=5432 dbname=mydb

[pgbouncer]
listen_port = 6432
pool_mode = transaction
max_client_conn = 5000          ; client connections accepted
default_pool_size = 20          ; server connections per (user, database)
reserve_pool_size = 5           ; extra connections when clients wait too long
max_prepared_statements = 200   ; protocol-level prepared statements in transaction mode (1.21+)
server_idle_timeout = 600
```

In transaction mode a client may get a different backend for each transaction, so **session-scoped state does not carry over**: session-level `SET`, `LISTEN`, session advisory locks, temporary tables, and `WITH HOLD` cursors. Use `SET LOCAL` inside the transaction, or route those clients through a session-mode pool. Protocol-level prepared statements — what most drivers use — work in transaction mode since PgBouncer 1.21 when `max_prepared_statements` is non-zero, which has been the default since 1.24; SQL-level `PREPARE` still does not.

Alternatives include **PgDog** (load balancing and sharding, by the original author of PgCat, which has seen no commits since early 2025), **Odyssey** (multi-threaded), **Supavisor**, and managed proxies such as **Amazon RDS Proxy**. Applications also keep a client-side pool; with PgBouncer in front it should be small.

### Sizing the pool

**Little's law** gives the number of connections you actually use: arrival rate times time held. At 2,000 transactions per second lasting 4 ms each, an average of $2000 \times 0.004 = 8$ server connections are busy. If the application holds a transaction open during a 100 ms call to another service, the same traffic needs over 200. Shortening transactions does more than any pool setting.

More connections do not mean more throughput. Once CPUs and storage are saturated, extra concurrent queries add context switching and lock contention, and latency rises for everyone. A widely used starting point for the number of *active* server connections, from the PostgreSQL community via the HikariCP project, is:

$$
\text{connections} \approx 2 \times n_{\text{cores}} + n_{\text{effective spindles}}
$$

On an 8-core server with SSD storage that suggests roughly 16–20 active connections — far fewer than most people guess. The spindle term is loosely defined for SSDs, so treat the formula as a starting point: load-test, watch latency percentiles and wait events, and adjust. The total across all pools and application instances must stay below `max_connections` minus superuser and replication reserves.

```python
# Application-side pool (SQLAlchemy 2.x + psycopg 3) pointed at PgBouncer
from sqlalchemy import create_engine

engine = create_engine(
    "postgresql+psycopg://app@pgbouncer:6432/mydb",
    pool_size=5,          # steady-state connections per process
    max_overflow=5,       # temporary extra under bursts
    pool_timeout=5,       # fail fast instead of queueing forever
    pool_pre_ping=True,   # detect dead connections before use
    pool_recycle=1800,    # replace connections periodically
)
```

## Monitoring

PostgreSQL exposes its internal counters through the cumulative statistics system — the `pg_stat_*` and `pg_statio_*` views — which dashboards (Prometheus `postgres_exporter`, Datadog, Grafana, CloudWatch Database Insights) ultimately scrape. Knowing the raw views lets you investigate when a dashboard lacks the panel you need.

Two frameworks help decide what to watch: the **USE method** (for each resource: utilization, saturation, errors) and the **golden signals** (latency, traffic, errors, saturation). For a database, "resources" include CPU, memory, disk I/O, WAL volume, connection slots, locks, and the xmin horizon.

### Live activity: `pg_stat_activity`

```sql
-- What is every non-idle backend doing? The first query in any incident.
SELECT pid, usename, application_name, state,
       wait_event_type, wait_event,
       now() - xact_start  AS xact_age,
       now() - query_start AS query_age,
       left(query, 80)     AS query
FROM pg_stat_activity
WHERE state <> 'idle' AND backend_type = 'client backend'
ORDER BY xact_age DESC NULLS LAST;

-- Who is blocking whom
SELECT blocked.pid        AS blocked_pid,
       left(blocked.query, 60)  AS blocked_query,
       blocking.pid       AS blocking_pid,
       left(blocking.query, 60) AS blocking_query,
       blocking.state     AS blocking_state
FROM pg_stat_activity blocked
JOIN pg_stat_activity blocking
  ON blocking.pid = ANY (pg_blocking_pids(blocked.pid));
```

`wait_event_type` and `wait_event` say what a backend is waiting for (`Lock`, `LWLock`, `IO`, `Client`, ...); PostgreSQL 17 added the `pg_wait_events` view describing each event. Sampling these columns every second or so gives a poor man's "active session history" that shows where time goes during an incident.

### Query hotspots: `pg_stat_statements`

The most valuable extension for performance work. It aggregates statistics per normalized query (constants replaced by placeholders). It must be loaded at server start:

```ini
shared_preload_libraries = 'pg_stat_statements,auto_explain'
compute_query_id = on
track_io_timing = on
```

```sql
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;

SELECT calls,
       round(total_exec_time::numeric)    AS total_ms,
       round(mean_exec_time::numeric, 2)  AS mean_ms,
       rows,
       round(100.0 * shared_blks_hit
             / nullif(shared_blks_hit + shared_blks_read, 0), 1) AS hit_pct,
       left(query, 80) AS query
FROM pg_stat_statements
ORDER BY total_exec_time DESC
LIMIT 15;
```

Rank by **total** time, not mean. A 5 ms query called a million times an hour uses 5,000 seconds of execution time every hour, more than one core running flat out. A 2-second report run once a day is irrelevant beside it. Fix the top of the list, reset (`pg_stat_statements_reset()`), and re-measure.

### Tables, indexes, and I/O

```sql
-- Large tables read mostly by sequential scan may be missing an index
SELECT relname, seq_scan, seq_tup_read, idx_scan, n_live_tup
FROM pg_stat_user_tables
WHERE n_live_tup > 100000
ORDER BY seq_tup_read DESC
LIMIT 20;

-- Unused indexes: pure write and storage overhead.
-- Check replicas too - an index unused on the primary may serve replica reads.
SELECT s.relname AS table, s.indexrelname AS index, s.idx_scan,
       pg_size_pretty(pg_relation_size(s.indexrelid)) AS size
FROM pg_stat_user_indexes s
JOIN pg_index i USING (indexrelid)
WHERE s.idx_scan = 0 AND NOT i.indisunique
ORDER BY pg_relation_size(s.indexrelid) DESC;

-- Cluster-wide I/O by backend type and context (PostgreSQL 16+;
-- byte columns and WAL rows added in 18)
SELECT backend_type, object, context, reads, writes, extends, fsyncs
FROM pg_stat_io
WHERE reads > 0 OR writes > 0
ORDER BY writes DESC;
```

A buffer-cache hit ratio (`blks_hit / (blks_hit + blks_read)` in `pg_stat_database`) is worth trending, but it is a weak alert: a "read" may still be served from the operating system's page cache, and a healthy analytical workload can legitimately have a low ratio. Alert on latency and saturation; use the ratio to explain them.

### The slow-query log and `auto_explain`

Aggregates show *which* queries are expensive on average; the log captures individual slow executions with their parameters, which you need to reproduce and `EXPLAIN` them.

```sql
ALTER SYSTEM SET log_min_duration_statement = '500ms';
ALTER SYSTEM SET log_lock_waits = on;                   -- longer than deadlock_timeout; default in 19
ALTER SYSTEM SET log_autovacuum_min_duration = '10s';
ALTER SYSTEM SET auto_explain.log_min_duration = '1s';  -- requires auto_explain loaded
ALTER SYSTEM SET auto_explain.log_analyze = on;         -- actual rows/timing (adds overhead)
SELECT pg_reload_conf();
```

To investigate one query, run `EXPLAIN (ANALYZE, BUFFERS)` — in PostgreSQL 18 `BUFFERS` is included automatically with `ANALYZE`. Red flags: sequential scans on large tables, sorts or hashes spilling to disk, row estimates off by orders of magnitude (stale statistics or correlated columns), and nested loops driving millions of inner iterations. Plan-reading is covered in [Indexing & Query Execution](indexing-and-queries.html).

### What to alert on

| Signal | Source | Why |
|---|---|---|
| Query latency (p95/p99) per workload | `pg_stat_statements` deltas, application metrics | The symptom users feel |
| Replication lag | `pg_stat_replication` (`replay_lag`), replica `pg_last_xact_replay_timestamp()` | Data loss on failover; stale reads |
| Connections vs. `max_connections` | `pg_stat_activity` | New logins refused at the limit |
| Oldest transaction / `backend_xmin` age | `pg_stat_activity` | Blocks VACUUM; causes bloat |
| Inactive replication slots, retained WAL | `pg_replication_slots` | Can fill the WAL volume |
| Transaction-ID age | `age(datfrozenxid)` | Wraparound protection stops writes |
| WAL archiving failures | `pg_stat_archiver` (`failed_count`, `last_failed_time`) | PITR silently stops working; WAL piles up |
| Disk free (data and WAL volumes) | OS / cloud metric | A full disk halts writes |
| Deadlocks, rollbacks, temp-file bytes | `pg_stat_database` | Contention bugs; `work_mem` too small |
| Checkpoint frequency | `pg_stat_checkpointer` (PostgreSQL 17+) | Requested (not timed) checkpoints mean `max_wal_size` is too small |

## Capacity Planning

Capacity planning forecasts when each resource — CPU, memory, storage, IOPS, connections, WAL throughput — will run out, so capacity is added before users notice.

1. **Baseline** current usage from the monitoring views and host metrics.
2. **Project growth** with a model that fits the data: linear for steady growth, exponential or seasonal where appropriate.
3. **Find the knee.** Latency rises long before a resource reaches 100%. In the simplest queueing model (M/M/1), mean response time is $R = S / (1 - U)$ for service time $S$ and utilization $U$. A server with many cores or disks has a later, sharper knee, but the shape is the same.
4. **Subtract a safety margin** and convert the remaining headroom into a date.

<figure class="fig fig--small">
<svg viewBox="0 0 720 298" role="img" aria-label="M/M/1 response time against utilization, reaching 2 times at 50 percent, 5 times at 80 percent and 10 times at 90 percent.">
  <path class="grid" d="M70 250H630"/>
  <text x="62" y="254" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M70 195H630"/>
  <text x="62" y="199" class="t2" text-anchor="end">5×</text>
  <path class="grid" d="M70 140H630"/>
  <text x="62" y="144" class="t2" text-anchor="end">10×</text>
  <path class="grid" d="M70 85H630"/>
  <text x="62" y="89" class="t2" text-anchor="end">15×</text>
  <path class="grid" d="M70 30H630"/>
  <text x="62" y="34" class="t2" text-anchor="end">20×</text>
  <text x="70" y="270" class="t2" text-anchor="middle">0%</text>
  <text x="182" y="270" class="t2" text-anchor="middle">20%</text>
  <text x="294" y="270" class="t2" text-anchor="middle">40%</text>
  <text x="406" y="270" class="t2" text-anchor="middle">60%</text>
  <text x="518" y="270" class="t2" text-anchor="middle">80%</text>
  <text x="630" y="270" class="t2" text-anchor="middle">100%</text>
  <path class="axis" d="M70 30V250H630"/>
  <path class="s1" d="M70.0 239.0L72.8 238.9L75.6 238.9L78.4 238.8L81.2 238.8L84.0 238.7L86.8 238.7L89.6 238.6L92.4 238.5L95.2 238.5L98.0 238.4L100.8 238.4L103.6 238.3L106.4 238.2L109.2 238.2L112.0 238.1L114.8 238.0L117.6 238.0L120.4 237.9L123.2 237.8L126.0 237.8L128.8 237.7L131.6 237.6L134.4 237.6L137.2 237.5L140.0 237.4L142.8 237.4L145.6 237.3L148.4 237.2L151.2 237.1L154.0 237.1L156.8 237.0L159.6 236.9L162.4 236.8L165.2 236.7L168.0 236.7L170.8 236.6L173.6 236.5L176.4 236.4L179.2 236.3L182.0 236.2L184.8 236.2L187.6 236.1L190.4 236.0L193.2 235.9L196.0 235.8L198.8 235.7L201.6 235.6L204.4 235.5L207.2 235.4L210.0 235.3L212.8 235.2L215.6 235.1L218.4 235.0L221.2 234.9L224.0 234.8L226.8 234.7L229.6 234.6L232.4 234.5L235.2 234.4L238.0 234.3L240.8 234.2L243.6 234.1L246.4 233.9L249.2 233.8L252.0 233.7L254.8 233.6L257.6 233.5L260.4 233.3L263.2 233.2L266.0 233.1L268.8 232.9L271.6 232.8L274.4 232.7L277.2 232.5L280.0 232.4L282.8 232.3L285.6 232.1L288.4 232.0L291.2 231.8L294.0 231.7L296.8 231.5L299.6 231.4L302.4 231.2L305.2 231.0L308.0 230.9L310.8 230.7L313.6 230.5L316.4 230.4L319.2 230.2L322.0 230.0L324.8 229.8L327.6 229.6L330.4 229.4L333.2 229.2L336.0 229.0L338.8 228.8L341.6 228.6L344.4 228.4L347.2 228.2L350.0 228.0L352.8 227.8L355.6 227.6L358.4 227.3L361.2 227.1L364.0 226.8L366.8 226.6L369.6 226.3L372.4 226.1L375.2 225.8L378.0 225.6L380.8 225.3L383.6 225.0L386.4 224.7L389.2 224.4L392.0 224.1L394.8 223.8L397.6 223.5L400.4 223.2L403.2 222.8L406.0 222.5L408.8 222.2L411.6 221.8L414.4 221.4L417.2 221.1L420.0 220.7L422.8 220.3L425.6 219.9L428.4 219.4L431.2 219.0L434.0 218.6L436.8 218.1L439.6 217.6L442.4 217.2L445.2 216.7L448.0 216.2L450.8 215.6L453.6 215.1L456.4 214.5L459.2 213.9L462.0 213.3L464.8 212.7L467.6 212.1L470.4 211.4L473.2 210.7L476.0 210.0L478.8 209.3L481.6 208.5L484.4 207.7L487.2 206.9L490.0 206.0L492.8 205.1L495.6 204.2L498.4 203.2L501.2 202.2L504.0 201.1L506.8 200.0L509.6 198.8L512.4 197.6L515.2 196.3L518.0 195.0L520.8 193.6L523.6 192.1L526.4 190.5L529.2 188.9L532.0 187.1L534.8 185.3L537.6 183.3L540.4 181.2L543.2 179.0L546.0 176.7L548.8 174.1L551.6 171.4L554.4 168.5L557.2 165.4L560.0 162.0L562.8 158.3L565.6 154.3L568.4 150.0L571.2 145.2L574.0 140.0L576.8 134.2L579.6 127.8L582.4 120.6L585.2 112.5L588.0 103.3L590.8 92.9L593.6 80.8L596.4 66.7L599.2 50.0L602.0 30.0"/>
  <circle class="f1" cx="350" cy="228" r="5"/>
  <text x="340" y="218" class="th" text-anchor="end">2× at 50%</text>
  <circle class="f1" cx="518" cy="195" r="5"/>
  <text x="508" y="185" class="th" text-anchor="end">5× at 80%</text>
  <circle class="f1" cx="574" cy="140" r="5"/>
  <text x="564" y="130" class="th" text-anchor="end">10× at 90%</text>
  <text x="350" y="290" class="t2" text-anchor="middle">utilization</text>
  <text x="10" y="16" class="t2">response time, in multiples of service time</text>
</svg>
<figcaption>Response time in an M/M/1 queue, 1/(1 − U). Going from 80% to 90% utilization costs as much added latency as going from idle to 83%.</figcaption>
</figure>

For a resource consumed at a steady rate:

$$
t_{\text{runway}} = \frac{C_{\text{threshold}} - C_{\text{now}}}{r_{\text{growth}}}
$$

```sql
SELECT pg_size_pretty(pg_database_size(current_database())) AS db_size;

-- Largest relations: where growth and bloat concentrate
SELECT relname,
       pg_size_pretty(pg_total_relation_size(relid)) AS total,
       pg_size_pretty(pg_relation_size(relid))       AS heap,
       pg_size_pretty(pg_indexes_size(relid))        AS indexes
FROM pg_statio_user_tables
ORDER BY pg_total_relation_size(relid) DESC
LIMIT 20;
```

**Worked example.** A 400 GB database grows 12 GB per week on a 1 TB volume, and the team wants to stay below 80% (about 820 GB):

$$
t_{\text{runway}} = \frac{820\ \text{GB} - 400\ \text{GB}}{12\ \text{GB/week}} = 35\ \text{weeks}
$$

About eight months of headroom. New indexes, retained WAL (from lagging replicas or slots), and bloat all steepen the slope, so re-run the projection when growth changes. Plan for whichever resource runs out first — a database can have ample disk and still be short of IOPS, memory for its working set, or connection slots.

## Upgrades

PostgreSQL releases a major version each year and supports each for five years; minor releases (security and bug fixes only) come quarterly and should be applied promptly. PostgreSQL 14 reached end of life on 12 November 2026, and 15 follows in November 2027.

| Method | Downtime | Notes |
|---|---|---|
| Minor upgrade (e.g. 18.6 to 18.7) | A restart | Binary replacement; read the release notes for occasional post-upgrade steps such as reindexing |
| `pg_upgrade --link` or `--swap` (18+) | Minutes, independent of data size | Rewrites the catalog only; take a backup first. Preserves planner statistics when the target is 18 or later |
| Logical replication to a new cluster | Seconds at cutover | Replicate into the new version, verify, then switch traffic; sequences and DDL need separate handling |
| Dump and restore | Hours for large databases | Simplest; also changes platform or encoding |

Moving to 19 needs a few checks beyond the usual ones: just-in-time compilation is now off by default, which can slow large analytical queries; RADIUS authentication is gone; indexes using full-text search or `pg_trgm` should be rebuilt, because text is now classified with the database's locale provider; and `pg_upgrade` refuses clusters that have `btree_gist` indexes on `inet` or `cidr` columns.

Test the application against the new version first; planner changes occasionally alter important plans, which `pg_stat_statements` comparisons before and after will reveal.

## Incident Response

When a database incident hits — timeouts, broken replication, a nearly full disk — a repeatable order of work beats improvisation.



1. **Assess.** Is the database up and accepting connections? Check connection counts, the oldest transaction, lock waits, replication lag, and disk space.

   ```sql
   SELECT count(*) FILTER (WHERE state = 'active')              AS active,
          count(*) FILTER (WHERE state = 'idle in transaction') AS idle_in_txn,
          count(*) FILTER (WHERE wait_event_type = 'Lock')      AS waiting_on_locks,
          count(*)                                              AS total,
          max(now() - xact_start)                               AS oldest_txn
   FROM pg_stat_activity
   WHERE backend_type = 'client backend';
   ```

2. **Mitigate.** Apply reversible first aid: cancel a runaway query, terminate a session that holds locks or pins the xmin horizon, shed load at the pooler, or add disk.

   ```sql
   SELECT pg_cancel_backend(12345);     -- cancel the current query (gentle)
   SELECT pg_terminate_backend(12345);  -- end the session (rolls back its transaction)
   ```

   Never delete files from `pg_wal` by hand to free space; find what is retaining WAL (a failing `archive_command`, an inactive replication slot) and fix that instead.

3. **Diagnose** root cause once the system is stable, using `pg_stat_statements`, the logs, wait events, and `EXPLAIN`.
4. **Recover.** Fail over to a standby if the primary is lost; use PITR (into a separate instance where possible) if data was damaged.
5. **Learn.** Write a blameless postmortem whose output is concrete: a new alert, a changed setting, a runbook step, a guardrail.

Server-side timeouts are the most effective guardrails against repeat incidents. Set them per role or per application rather than globally:

```sql
ALTER ROLE app SET statement_timeout = '30s';
ALTER ROLE app SET idle_in_transaction_session_timeout = '60s';
ALTER ROLE app SET lock_timeout = '5s';           -- especially for migrations
ALTER ROLE app SET transaction_timeout = '5min';  -- PostgreSQL 17+
```

Most severe database incidents are made worse by a hurried second action: a `VACUUM FULL` that locks a critical table mid-outage, a restore over the only good copy, a failover to a lagging standby that discards committed transactions. State the intended change, confirm it is reversible, then act.

## See also

- [Storage Engines & Recovery](storage-internals.html) — the WAL, buffer pool, and checkpoints these operations rest on
- [Indexing & Query Execution](indexing-and-queries.html) — reading `EXPLAIN` to fix the queries surfaced here
- [Transactions & Concurrency](transactions-and-concurrency.html) — why MVCC produces the dead tuples VACUUM reclaims
- [Replication & Consensus](replication-and-consensus.html) — streaming replication, failover, and quorums
- [Schema Evolution & Migrations](schema-evolution-and-migrations.html) — running DDL safely on a live database
