---
layout: docs
title: "Linux: Filesystems & Storage"
description: "What happens between write() and the disk: the page cache, fsync and crash safety, how ext4, XFS and btrfs differ, and io_uring."
permalink: /docs/linux/filesystems-and-storage.html
---

`write()` returning success means the kernel has your data. It does not mean the disk has it. This page follows a write from the program to stable storage, shows how to replace a file without risking its contents, compares the main filesystems, and explains how to issue I/O without a system call per operation.

## What a file descriptor refers to

The **virtual filesystem** (VFS) is the layer that lets `read()` work the same on ext4, NFS, a pipe or `/proc`. It is built from a few kinds of object:

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="File descriptors in two processes point to open file objects, which point to one inode, which points to cached pages and disk blocks. Two directory entries also point to the inode.">
<defs><marker id="lx-vfs" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="th" x="75" y="20" text-anchor="middle">Per process</text>
<text class="th" x="245" y="20" text-anchor="middle">System-wide</text>
<text class="th" x="425" y="20" text-anchor="middle">One per file</text>
<text class="th" x="620" y="20" text-anchor="middle">Page cache and disk</text>
<rect class="w1" x="10" y="34" width="130" height="96" rx="5"/>
<text class="t2" x="22" y="56">process A</text>
<text class="tm" x="22" y="80">fd 3</text>
<text class="tm" x="22" y="104">fd 4 (dup)</text>
<rect class="w1" x="10" y="150" width="130" height="70" rx="5"/>
<text class="t2" x="22" y="172">process B</text>
<text class="tm" x="22" y="198">fd 3</text>
<rect class="w2" x="170" y="50" width="150" height="70" rx="5"/>
<text class="th" x="182" y="72">open file</text>
<text class="t2" x="182" y="92">offset 8192</text>
<text class="t2" x="182" y="110">O_RDWR</text>
<rect class="w2" x="170" y="150" width="150" height="70" rx="5"/>
<text class="th" x="182" y="172">open file</text>
<text class="t2" x="182" y="192">offset 0</text>
<text class="t2" x="182" y="210">O_RDONLY</text>
<rect class="w3" x="350" y="90" width="150" height="86" rx="5"/>
<text class="th" x="362" y="112">inode 814733</text>
<text class="t2" x="362" y="132">size, mode, owner</text>
<text class="t2" x="362" y="150">link count 2</text>
<text class="t2" x="362" y="168">extent map</text>
<rect class="w4" x="530" y="50" width="180" height="70" rx="5"/>
<text class="th" x="542" y="72">address_space</text>
<text class="t2" x="542" y="92">cached folios, dirty flags</text>
<text class="t2" x="542" y="110">shared by every opener</text>
<rect class="box" x="530" y="150" width="180" height="70" rx="5"/>
<text class="th" x="542" y="172">blocks on the device</text>
<text class="t2" x="542" y="192">found through the extents</text>
<path class="edge" d="M66 76H167" marker-end="url(#lx-vfs)"/>
<path class="edge" d="M130 100C150 100 150 86 167 86" marker-end="url(#lx-vfs)"/>
<path class="edge" d="M66 194C120 194 130 186 167 186" marker-end="url(#lx-vfs)"/>
<path class="edge" d="M320 86C336 86 336 118 347 118" marker-end="url(#lx-vfs)"/>
<path class="edge" d="M320 186C336 186 336 150 347 150" marker-end="url(#lx-vfs)"/>
<path class="edge" d="M500 118C516 118 514 86 527 86" marker-end="url(#lx-vfs)"/>
<path class="edge" d="M500 150C516 150 514 186 527 186" marker-end="url(#lx-vfs)"/>
<rect class="box" x="170" y="256" width="150" height="34" rx="5"/>
<text class="tm" x="245" y="278" text-anchor="middle">/srv/a.log</text>
<rect class="box" x="350" y="256" width="150" height="34" rx="5"/>
<text class="tm" x="425" y="278" text-anchor="middle">/srv/b.log</text>
<path class="edge" d="M245 256C245 236 385 244 385 179" marker-end="url(#lx-vfs)"/>
<path class="edge" d="M425 256V179" marker-end="url(#lx-vfs)"/>
<text class="t2" x="512" y="270">directory entries: names that</text>
<text class="t2" x="512" y="287">point at an inode</text>
</svg>
<figcaption>What a file descriptor reaches. The offset lives in the open file, so <code>dup</code> and <code>fork</code> share it and a second <code>open</code> does not. The data lives behind the inode, so a file that has lost both names still occupies its blocks while anything has it open.</figcaption>
</figure>

- A **file descriptor** is an index into a per-process table.
- An **open file** holds the current offset and the access mode. `dup()` and `fork()` share it, so a parent and child writing to the same descriptor append after each other. Opening the file again creates a second one with its own offset.
- An **inode** is the file itself: size, permissions, timestamps, and the map from file offsets to disk blocks.
- A **directory entry** maps a name to an inode. Hard links are several entries for one inode. The kernel caches entries (the *dentry cache*), including failed lookups.

This structure explains several common puzzles:

**The disk is full, but `du` finds nothing.** Deleting a file removes a name. The blocks are freed when the last name *and* the last open descriptor are gone. A log file deleted while the daemon still writes to it keeps growing without a name. `lsof +L1` lists open files with a link count below one:

```console
$ sudo lsof +L1
COMMAND   PID     USER  FD   TYPE DEVICE  SIZE/OFF NLINK  NODE NAME
python3 96736     root   3w   REG   8,48 104857600     0 52657 /data/log (deleted)
```

Restart the process, or empty the file through `: > /proc/96736/fd/3`.

**"No space left on device" with free space.** On ext4 the number of inodes is fixed when the filesystem is made, and many tiny files can exhaust them first. Compare `df -h` with `df -i`.

**`mv` is instant or slow.** Within a filesystem, `rename()` changes directory entries. Across filesystems it fails with `EXDEV`, and `mv` falls back to copying.

## The life of a write

A normal (**buffered**) write copies data into the page cache, marks those pages dirty, and returns. In our test the median 4 KiB write took 3 µs. Writeback threads send dirty pages to the device later.

<figure class="fig">
<svg viewBox="0 0 720 308" role="img" aria-label="Four places a write passes through: application buffer, page cache, device write cache, stable media. Reaching the page cache survives a process crash, reaching the device survives a kernel panic, reaching stable media survives a power cut.">
<defs><marker id="lx-dur" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="w1" x="10" y="60" width="160" height="62" rx="5"/>
<text class="th" x="90" y="86" text-anchor="middle">Application buffer</text>
<text class="t2" x="90" y="106" text-anchor="middle">stdio, language runtime</text>
<path class="edge" d="M170 91H188" marker-end="url(#lx-dur)"/>
<rect class="w2" x="190" y="60" width="160" height="62" rx="5"/>
<text class="th" x="270" y="86" text-anchor="middle">Page cache</text>
<text class="t2" x="270" y="106" text-anchor="middle">dirty folios in kernel RAM</text>
<path class="edge" d="M350 91H368" marker-end="url(#lx-dur)"/>
<rect class="w4" x="370" y="60" width="160" height="62" rx="5"/>
<text class="th" x="450" y="86" text-anchor="middle">Device write cache</text>
<text class="t2" x="450" y="106" text-anchor="middle">volatile RAM on the drive</text>
<path class="edge" d="M530 91H548" marker-end="url(#lx-dur)"/>
<rect class="w3" x="550" y="60" width="160" height="62" rx="5"/>
<text class="th" x="630" y="86" text-anchor="middle">Stable media</text>
<text class="t2" x="630" y="106" text-anchor="middle">flash or platters</text>
<text class="tm" x="180" y="40" text-anchor="middle">fflush, write()</text>
<text class="tm" x="360" y="40" text-anchor="middle">writeback</text>
<text class="tm" x="540" y="40" text-anchor="middle">FLUSH / FUA</text>
<path class="grid" d="M180 46V84"/>
<path class="grid" d="M360 46V84"/>
<path class="grid" d="M540 46V84"/>
<text class="th" x="10" y="152">Data that has got this far survives:</text>
<text x="176" y="185" text-anchor="end">a process crash</text>
<rect class="w2" x="190" y="170" width="520" height="20" rx="3"/>
<text x="356" y="215" text-anchor="end">a kernel panic</text>
<rect class="w4" x="370" y="200" width="340" height="20" rx="3"/>
<text x="536" y="245" text-anchor="end">a power cut</text>
<rect class="w3" x="550" y="230" width="160" height="20" rx="3"/>
<path class="edge" d="M190 278H708" marker-end="url(#lx-dur)"/>
<text class="t2" x="449" y="298" text-anchor="middle">fsync() returns only when the data has come all this way</text>
</svg>
<figcaption>Where a write can be when something fails. A drive with power-loss protection makes its cache as good as stable media, which is why <code>fsync</code> is far cheaper there.</figcaption>
</figure>

Four settings control writeback. Their usual defaults are:

| Setting | Default | Meaning |
|---|---|---|
| `vm.dirty_writeback_centisecs` | 500 | Writeback threads wake every 5 s |
| `vm.dirty_expire_centisecs` | 3000 | Data dirty for 30 s must be written |
| `vm.dirty_background_ratio` | 10 | Above this percentage of available memory, start writing in the background |
| `vm.dirty_ratio` | 20 | Above this, the writing process itself is made to wait |

The last two are percentages, and on a server with 256 GiB they allow tens of gigabytes of dirty data. When a slow disk has to absorb that, writers freeze for seconds and an unrelated `fsync` can get stuck behind it. Setting `vm.dirty_background_bytes` and `vm.dirty_bytes` to a second or two of the disk's throughput makes stalls shorter and more frequent, which most services prefer.

### Asking for durability

| Call | Waits until these are on stable storage |
|---|---|
| `write()` | Nothing |
| `fdatasync(fd)` | The file's data, and metadata needed to read it back (such as a new size) |
| `fsync(fd)` | The above plus the rest of the inode, such as timestamps |
| `open(…, O_DSYNC)` | Every write behaves as if followed by `fdatasync` |
| `open(…, O_DIRECT)` | **Nothing**: it bypasses the page cache but not the drive's cache |
| `sync_file_range()` | Nothing dependable: it flushes neither metadata nor the drive's cache |

The cost depends on what must change. In our test, overwriting an existing block and calling `fdatasync` had a median of 0.19 ms, while appending a block and calling `fsync` took 14 ms. Appending changes the file size and allocates space, so the filesystem had to commit its journal as well. This is why databases preallocate and recycle their log files.

### Replacing a file safely

Overwriting a configuration file in place leaves a window in which a crash produces an empty or half-written file. The correct sequence writes a new file and switches the name:

```python
import os

def atomic_write(path: str, data: bytes) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        view = memoryview(data)
        while view:                      # write() may accept only part
            view = view[os.write(fd, view):]
        os.fsync(fd)                     # 1. contents are durable before the name points at them
    finally:
        os.close(fd)
    os.replace(tmp, path)                # 2. readers see the old file or the new one, never a mix
    dirfd = os.open(os.path.dirname(path) or ".", os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(dirfd)                  # 3. the rename itself is durable
    finally:
        os.close(dirfd)
```

Each step has a purpose. Without step 1, a crash after the rename may leave the new name pointing at data that was never written. (ext4 detects this pattern and flushes the data anyway, but that is a courtesy, not a rule.) Without step 3, the file is intact but the old version may reappear after a power cut. The same applies to a newly created file: `fsync` on the file does not guarantee that its directory entry is durable.

### When fsync fails

If writing back a dirty page fails, the kernel reports the error to `fsync` once for each open file, then marks the page **clean**. It does this because a page that can never be written could otherwise never be freed. A second `fsync` therefore returns success although the data was lost.

> **Do not retry a failed fsync.** Treat it as data loss: stop, and recover from a log. PostgreSQL learned this in 2018 and now crashes deliberately so that it can replay its write-ahead log. Before Linux 4.13 some errors were not reported at all.
{: .danger }

## Surviving a crash: journals and copy-on-write

Appending to a file changes several disk blocks: the data, the inode, the allocation bitmap. A crash can leave any subset written. Filesystems solve this in two ways.

**Journaling** (ext4, XFS) writes the intended metadata changes to a log first, followed by a commit record. After a crash, committed transactions are replayed and incomplete ones ignored. ext4 has three modes:

| `data=` | What is journaled | After a crash |
|---|---|---|
| `ordered` (default) | Metadata, with data blocks written before the commit | No stale garbage in newly extended files |
| `writeback` | Metadata only, in any order | Files may contain old disk contents |
| `journal` | Metadata and data | Strongest, but data is written twice |

The journal protects the *filesystem's* consistency. In the default mode it does not make an overwrite of your data atomic: after a crash a file may hold some old blocks and some new ones.

**Copy-on-write** (btrfs, and OpenZFS outside the kernel tree) never overwrites live blocks. It writes new ones, then switches the root of the tree.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 244" role="img" aria-label="A copy-on-write tree before and after modifying one block. The new block, its parent and a new root are written; everything else is shared with the snapshot.">
<defs><marker id="lx-cow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="th" x="10" y="20">Before the write</text>
<text class="th" x="380" y="20">After writing block C, with a snapshot kept</text>
<path class="edge" d="M160 70L90 110"/>
<path class="edge" d="M160 70L230 110"/>
<path class="edge" d="M90 138L50 180"/>
<path class="edge" d="M90 138L130 180"/>
<path class="edge" d="M230 138L190 180"/>
<path class="edge" d="M230 138L270 180"/>
<rect class="w1" x="128" y="42" width="64" height="28" rx="5"/>
<text x="160" y="61" text-anchor="middle">root</text>
<rect class="w1" x="63" y="110" width="54" height="28" rx="5"/>
<text x="90" y="129" text-anchor="middle">n1</text>
<rect class="w1" x="203" y="110" width="54" height="28" rx="5"/>
<text x="230" y="129" text-anchor="middle">n2</text>
<rect class="w1" x="27" y="180" width="46" height="28" rx="5"/>
<text x="50" y="199" text-anchor="middle">A</text>
<rect class="w1" x="107" y="180" width="46" height="28" rx="5"/>
<text x="130" y="199" text-anchor="middle">B</text>
<rect class="w1" x="167" y="180" width="46" height="28" rx="5"/>
<text x="190" y="199" text-anchor="middle">C</text>
<rect class="w1" x="247" y="180" width="46" height="28" rx="5"/>
<text x="270" y="199" text-anchor="middle">D</text>
<path class="edge" d="M490 70L430 110"/>
<path class="edge" d="M490 70L550 110"/>
<path class="edge" d="M430 138L395 180"/>
<path class="edge" d="M430 138L460 180"/>
<path class="edge" d="M550 138L525 180"/>
<path class="edge" d="M550 138L590 180"/>
<path class="s2" d="M630 70L430 110"/>
<path class="s2" d="M630 70L660 110"/>
<path class="s2" d="M660 138L660 180"/>
<path class="s2" d="M660 138L590 180"/>
<rect class="w1" x="448" y="42" width="84" height="28" rx="5"/>
<text x="490" y="61" text-anchor="middle">snapshot</text>
<rect class="w2" x="588" y="42" width="84" height="28" rx="5"/>
<text x="630" y="61" text-anchor="middle">new root</text>
<rect class="w1" x="403" y="110" width="54" height="28" rx="5"/>
<text x="430" y="129" text-anchor="middle">n1</text>
<rect class="w1" x="523" y="110" width="54" height="28" rx="5"/>
<text x="550" y="129" text-anchor="middle">n2</text>
<rect class="w2" x="633" y="110" width="54" height="28" rx="5"/>
<text x="660" y="129" text-anchor="middle">n2'</text>
<rect class="w1" x="372" y="180" width="46" height="28" rx="5"/>
<text x="395" y="199" text-anchor="middle">A</text>
<rect class="w1" x="437" y="180" width="46" height="28" rx="5"/>
<text x="460" y="199" text-anchor="middle">B</text>
<rect class="w1" x="502" y="180" width="46" height="28" rx="5"/>
<text x="525" y="199" text-anchor="middle">C</text>
<rect class="w1" x="567" y="180" width="46" height="28" rx="5"/>
<text x="590" y="199" text-anchor="middle">D</text>
<rect class="w2" x="637" y="180" width="46" height="28" rx="5"/>
<text x="660" y="199" text-anchor="middle">C'</text>
<text class="t2" x="10" y="234">Orange: newly written. Blue: untouched, shared by both trees.</text>
</svg>
<figcaption>A copy-on-write update never overwrites live data: it writes a new block C', a new parent and a new root, then switches the root pointer in one atomic step. A snapshot is just a reference that keeps the old root alive.</figcaption>
</figure>

Snapshots, checksums on data and cheap clones follow from this design. So does its weakness: a database file or virtual machine image that is rewritten at random becomes scattered over the disk, and each small write also rewrites the path to the root. btrfs offers `chattr +C` on an empty file or directory to turn copy-on-write off, which gives up checksums for those files.

## Choosing a filesystem

| | ext4 | XFS | btrfs |
|---|---|---|---|
| Design | Journal, extents, block groups | Journal, B+ trees, parallel allocation groups | Copy-on-write B-trees |
| Default in | Ubuntu, Debian | RHEL, Fedora Server | Fedora Workstation, openSUSE |
| Largest filesystem | 1 EiB | 8 EiB | 16 EiB |
| Largest file (4 KiB blocks) | 16 TiB | 8 EiB | 16 EiB |
| Shrink | Offline | Not in practice | Online |
| Snapshots, data checksums, compression | No | No | Yes |
| File clones (`cp --reflink`) | No | Yes | Yes |
| Several devices | Through LVM or md | Through LVM or md | Built in: RAID 0, 1, 10 |
| Good for | General use, small systems | Large files, many parallel writers, databases | Snapshots, workstations, backup targets |

Three notes, as of December 2026:

- btrfs lists its **RAID 5 and 6 profiles as unstable** in its [status page](https://btrfs.readthedocs.io/en/latest/Status.html). Put btrfs on md RAID, or use RAID 1 or 10.
- **bcachefs** was removed from the mainline kernel in 6.18 and is developed as an external module.
- The gap between ext4 and XFS on ordinary workloads is small and changes with every release. Choose by operational features and by what your team knows how to repair.

Containers add **OverlayFS**, which stacks a writable directory over read-only image layers. The first write to a file from a lower layer copies the whole file up, so databases belong on volumes; see [Docker Storage & Security](../technology/docker/storage-security.html).

## The block layer

Below the filesystem, requests are merged and queued for the device. Modern NVMe drives have many hardware queues, and Linux gives each CPU its own software queue so that they can work in parallel. An I/O scheduler may sit in between:

| Scheduler | Behaviour | Use |
|---|---|---|
| `none` | Pass requests straight through | Fast NVMe |
| `mq-deadline` | Sort, but bound how long a request can wait | SATA SSDs and hard disks |
| `kyber` | Limit queue depth to meet latency targets | Fast shared devices |
| `bfq` | Fair shares per process or cgroup, higher CPU cost | Desktops, slow disks |

Read or change it in `/sys/block/<dev>/queue/scheduler`.

When reading `iostat -x`, look at `r_await` and `w_await` (average latency including queueing) and `aqu-sz` (average queue length). `%util` is the fraction of time at least one request was in flight. A hard disk at 100% is saturated, but an SSD that can serve 64 requests at once reaches 100% `%util` with a single slow stream of them.

## Bypassing and tuning the cache

- **`O_DIRECT`** transfers between the program's buffer and the device. Buffers, offsets and lengths must be aligned, usually to the logical block size; `statx()` with `STATX_DIOALIGN` reports the requirement. Databases with their own buffer pool use it to avoid caching everything twice.
- **`RWF_DONTCACHE`** (Linux 6.14) is a middle way for `preadv2` and `pwritev2`. It uses the page cache for the transfer and drops the pages afterwards, with no alignment rules. It suits backups and scans that would otherwise push useful data out.
- **`posix_fadvise`** gives hints: `POSIX_FADV_SEQUENTIAL` enlarges readahead, `POSIX_FADV_RANDOM` turns it off, and `POSIX_FADV_DONTNEED` drops clean pages.
- **`mmap`** maps the cache into the address space, so reads become memory accesses. The price is that an I/O error arrives as `SIGBUS`, and any access may block for a disk read with no way to do it asynchronously.
- **Atomic writes** (`RWF_ATOMIC`, Linux 6.11 for block devices, 6.13 for ext4 and XFS) guarantee that a block larger than a sector is written entirely or not at all, if the device supports it, with direct I/O. ext4 depends on the hardware; since 6.16 XFS can fall back to copy-on-write. The use is to replace the double writes that databases perform against torn pages.

## io_uring

`epoll` tells a program when a socket is ready. It never worked for regular files, because a file is always "ready" even when a read would block for 10 ms on the disk. The older answers were thread pools, or Linux AIO, which was asynchronous only for direct I/O.

**io_uring** (Linux 5.1, 2019) takes a different approach: the program describes operations, and the kernel reports results. Both directions are ring buffers in shared memory.

<figure class="fig">
<svg viewBox="0 0 720 306" role="img" aria-label="Submission and completion rings in memory shared by application and kernel. The application fills submission entries, one io_uring_enter call submits the batch, the kernel posts completions, and the application reads them without a system call.">
<defs><marker id="lx-ur" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="box" x="10" y="20" width="700" height="96" rx="5"/>
<text class="th" x="24" y="42">Application</text>
<rect class="box" x="10" y="230" width="700" height="66" rx="5"/>
<text class="th" x="24" y="254">Kernel</text>
<text class="t2" x="24" y="274">issues the operations, retries when</text>
<text class="t2" x="24" y="289">they are ready, posts results</text>
<rect class="hot" x="10" y="124" width="700" height="98" rx="5"/>
<text class="th" x="24" y="146">Shared memory</text>
<text class="t2" x="24" y="166">mapped by both</text>
<text class="t2" x="24" y="181">sides, no copying</text>
<rect class="w1" x="180" y="150" width="30" height="30" rx="3"/>
<rect class="w3" x="470" y="150" width="30" height="30" rx="3"/>
<rect class="w1" x="214" y="150" width="30" height="30" rx="3"/>
<rect class="w3" x="504" y="150" width="30" height="30" rx="3"/>
<rect class="w1" x="248" y="150" width="30" height="30" rx="3"/>
<rect class="w3" x="538" y="150" width="30" height="30" rx="3"/>
<rect class="w1" x="282" y="150" width="30" height="30" rx="3"/>
<rect class="box" x="572" y="150" width="30" height="30" rx="3"/>
<rect class="box" x="316" y="150" width="30" height="30" rx="3"/>
<rect class="box" x="606" y="150" width="30" height="30" rx="3"/>
<rect class="box" x="350" y="150" width="30" height="30" rx="3"/>
<rect class="box" x="640" y="150" width="30" height="30" rx="3"/>
<text class="t2" x="280" y="142" text-anchor="middle">submission queue (SQ)</text>
<text class="t2" x="570" y="142" text-anchor="middle">completion queue (CQ)</text>
<text class="t2" x="195" y="196" text-anchor="middle">read</text>
<text class="t2" x="229" y="196" text-anchor="middle">read</text>
<text class="t2" x="263" y="196" text-anchor="middle">send</text>
<text class="t2" x="297" y="196" text-anchor="middle">fsync</text>
<text class="t2" x="485" y="196" text-anchor="middle">4096</text>
<text class="t2" x="519" y="196" text-anchor="middle">4096</text>
<text class="t2" x="553" y="196" text-anchor="middle">-104</text>
<path class="edge" d="M280 84V130" marker-end="url(#lx-ur)"/>
<text class="t2" x="280" y="76" text-anchor="middle">1. write entries, advance the tail</text>
<path class="edge" d="M280 204V246" marker-end="url(#lx-ur)"/>
<text class="t2" x="290" y="262">2. io_uring_enter(): once per batch</text>
<path class="edge" d="M570 246V204" marker-end="url(#lx-ur)"/>
<text class="t2" x="585" y="280" text-anchor="middle">3. post result and user_data</text>
<path class="edge" d="M570 130V84" marker-end="url(#lx-ur)"/>
<text class="t2" x="570" y="76" text-anchor="middle">4. read results, no system call</text>
</svg>
<figcaption>Two ring buffers replace one system call per operation. Results carry the value the system call would have returned, so <code>-104</code> is <code>-ECONNRESET</code>, and a <code>user_data</code> tag that says which request finished.</figcaption>
</figure>

This program reads 64 blocks from different places in a file:

```c
/* cc -O2 uring.c -luring -o uring && ./uring FILE     (FILE of at least 4 MiB) */
#include <fcntl.h>
#include <liburing.h>
#include <stdio.h>

enum { N = 64, SZ = 4096 };

int main(int argc, char **argv)
{
    static char buf[N][SZ];
    struct io_uring ring;
    int fd = argc > 1 ? open(argv[1], O_RDONLY) : -1;
    if (fd < 0 || io_uring_queue_init(N, &ring, 0) < 0)
        return fprintf(stderr, "setup failed\n"), 1;

    for (int i = 0; i < N; i++) {                  /* fill the submission ring: no system calls */
        struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
        io_uring_prep_read(sqe, fd, buf[i], SZ, (off_t)i * 16 * SZ);
        io_uring_sqe_set_data64(sqe, i);
    }
    io_uring_submit_and_wait(&ring, N);            /* one io_uring_enter() for all 64 */

    long bytes = 0;
    for (int i = 0; i < N; i++) {                  /* completions arrive in any order */
        struct io_uring_cqe *cqe;
        io_uring_wait_cqe(&ring, &cqe);
        if (cqe->res < 0)
            fprintf(stderr, "read %llu failed: %d\n", (unsigned long long)cqe->user_data, cqe->res);
        else
            bytes += cqe->res;
        io_uring_cqe_seen(&ring, cqe);
    }
    printf("%ld bytes\n", bytes);
    io_uring_queue_exit(&ring);
}
```

Under `strace -c` it makes one `io_uring_setup` and one `io_uring_enter` call. The gain is not only fewer system calls: the 64 reads are in flight together, so an SSD can serve them in parallel, where a `pread()` loop would wait for each in turn.

Further features build on the same rings. *Registered* buffers and files avoid repeated lookups. *Linked* entries run in order, such as a write followed by `fsync`. *Multishot* accept and receive post many completions for one submission. `IORING_SETUP_SQPOLL` has a kernel thread poll the submission queue, trading a CPU for no system calls at all.

> **io_uring is often switched off.** It has had a series of privilege-escalation bugs, and because operations do not pass through ordinary system calls, seccomp filters and audit rules written for `openat` or `connect` do not see them. Docker's default seccomp profile blocks it. The sysctl `kernel.io_uring_disabled` (Linux 6.6) is 0 for enabled, 1 for privileged processes and one chosen group, 2 for nobody. Software should keep a fallback.
{: .warning }

## Checking what you have

```bash
findmnt -t ext4,xfs,btrfs -o TARGET,SOURCE,FSTYPE,OPTIONS   # what is mounted, and how
df -h /var; df -i /var                                       # space, then inodes
lsblk -o NAME,ROTA,SCHED,LOG-SEC,PHY-SEC,MOUNTPOINT          # device properties
filefrag -v big.db | tail -1                                 # number of extents in a file
grep -E 'Dirty|Writeback:' /proc/meminfo                     # data waiting to be written
```

Mount options rarely need changing. The default `relatime` already avoids an inode write on most reads; `noatime` removes the rest. Prefer the weekly `fstrim.timer` to the `discard` option unless your distribution chooses otherwise. Never use `nobarrier` advice from old guides: barriers are what makes `fsync` true.

## See also

- [Storage Engines & Recovery](../technology/database-design/storage-internals.html): write-ahead logging, built on these guarantees.
- [Network & I/O Optimization](../optimization/network-io-optimization.html): queue depth, batching and zero-copy from the application side.
- [Processes & Memory](processes-and-memory.html): the page cache as part of memory management.
- [Kubernetes: Stateful Workloads](../technology/kubernetes/persistence.html): how volumes reach a pod.
