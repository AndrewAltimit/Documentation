"""
Toy storage structures: slotted page, buffer pool, B+ tree and LSM tree.

They show the mechanics, not a usable engine: single-threaded, no write-ahead
log, and the LSM runs stay in memory. Standard library only.
"""

import hashlib
import os
import random
import struct
import tempfile
import zlib
from bisect import bisect_left, bisect_right
from collections import OrderedDict

PAGE_SIZE = 8192


class Page:
    """Slotted page: records grow up from the header, the slot array grows
    down from the end. A slot number stays valid when the page is compacted."""

    HEADER = struct.Struct("<QHHI")  # page id, slot count, free offset, checksum
    SLOT = struct.Struct("<HH")  # record offset, length; offset 0 = deleted

    def __init__(self, page_id, data=None):
        self.page_id = page_id
        self.slot_count = 0
        self.free_offset = self.HEADER.size
        self.data = bytearray(PAGE_SIZE) if data is None else bytearray(data)
        if data is not None:
            stored_id, self.slot_count, self.free_offset, checksum = (
                self.HEADER.unpack_from(self.data)
            )
            if stored_id != page_id or checksum != self._checksum():
                raise IOError(f"page {page_id} is corrupt")

    def _checksum(self):
        return zlib.crc32(self.data[self.HEADER.size :])

    def to_bytes(self):
        self.HEADER.pack_into(
            self.data, 0, self.page_id, self.slot_count, self.free_offset,
            self._checksum(),
        )
        return bytes(self.data)

    def _slot_position(self, slot):
        return PAGE_SIZE - (slot + 1) * self.SLOT.size

    def free_space(self):
        return PAGE_SIZE - self.slot_count * self.SLOT.size - self.free_offset

    def insert(self, record):
        """Store a record and return its slot number, or None if it does not fit."""
        if len(record) + self.SLOT.size > self.free_space():
            return None
        slot, offset = self.slot_count, self.free_offset
        self.data[offset : offset + len(record)] = record
        self.slot_count += 1
        self.free_offset += len(record)
        self.SLOT.pack_into(self.data, self._slot_position(slot), offset, len(record))
        return slot

    def get(self, slot):
        if not 0 <= slot < self.slot_count:
            return None
        offset, length = self.SLOT.unpack_from(self.data, self._slot_position(slot))
        return bytes(self.data[offset : offset + length]) if offset else None

    def delete(self, slot):
        if self.get(slot) is None:
            return False
        self.SLOT.pack_into(self.data, self._slot_position(slot), 0, 0)
        return True

    def compact(self):
        """Close the holes left by deletes. Only slot contents change."""
        records = [(slot, self.get(slot)) for slot in range(self.slot_count)]
        self.free_offset = self.HEADER.size
        for slot, record in records:
            if record is not None:
                offset = self.free_offset
                self.data[offset : offset + len(record)] = record
                self.free_offset += len(record)
                self.SLOT.pack_into(
                    self.data, self._slot_position(slot), offset, len(record)
                )


class PageFile:
    """Pages stored back to back in one file; counts the I/O it does."""

    def __init__(self, path):
        self.file = open(path, "w+b")
        self.page_count = self.reads = self.writes = 0

    def allocate(self):
        page = Page(self.page_count)
        self.page_count += 1
        self.write(page)
        return page.page_id

    def read(self, page_id):
        self.reads += 1
        self.file.seek(page_id * PAGE_SIZE)
        return Page(page_id, self.file.read(PAGE_SIZE))

    def write(self, page):
        self.writes += 1
        self.file.seek(page.page_id * PAGE_SIZE)
        self.file.write(page.to_bytes())

    def close(self):
        self.file.close()


class BufferPool:
    """Fixed number of cached pages, least recently used unpinned page evicted."""

    def __init__(self, capacity, page_file):
        self.capacity = capacity
        self.page_file = page_file
        self.pages = OrderedDict()  # page id -> Page, least recently used first
        self.pins = {}
        self.dirty = set()

    def fetch(self, page_id):
        """Return the page, pinned. Every fetch needs a matching unpin."""
        if page_id in self.pages:
            self.pages.move_to_end(page_id)
        else:
            if len(self.pages) >= self.capacity:
                self._evict()
            self.pages[page_id] = self.page_file.read(page_id)
            self.pins[page_id] = 0
        self.pins[page_id] += 1
        return self.pages[page_id]

    def unpin(self, page_id, dirty=False):
        self.pins[page_id] -= 1
        if dirty:
            self.dirty.add(page_id)

    def flush(self, page_id):
        if page_id in self.dirty:
            # A real engine flushes the write-ahead log up to the page's LSN first.
            self.page_file.write(self.pages[page_id])
            self.dirty.discard(page_id)

    def _evict(self):
        for page_id in self.pages:
            if self.pins[page_id] == 0:
                self.flush(page_id)
                del self.pages[page_id], self.pins[page_id]
                return
        raise RuntimeError("all pages are pinned")


class Node:
    """B+ tree node. A leaf has one value per key; an inner node has one more
    child than keys, and keys[i] is the smallest key reachable through
    children[i + 1]."""

    def __init__(self, leaf):
        self.leaf = leaf
        self.keys = []
        self.values = []  # row values (leaf) or child nodes (inner)
        self.next = None  # right sibling, leaves only


class BPlusTree:
    """In-memory B+ tree with at most `max_keys` keys per node."""

    def __init__(self, max_keys=4):
        if max_keys < 3:
            raise ValueError("max_keys must be at least 3")
        self.max_keys = max_keys
        self.root = Node(leaf=True)

    def min_keys(self, node):
        return (self.max_keys + 1) // 2 if node.leaf else self.max_keys // 2

    def _descend(self, key):
        """Path from the root as [(node, child index), ...], and the leaf."""
        path, node = [], self.root
        while not node.leaf:
            # A key equal to a separator lives to its right, hence bisect_right.
            i = bisect_right(node.keys, key)
            path.append((node, i))
            node = node.values[i]
        return path, node

    def search(self, key):
        _, leaf = self._descend(key)
        i = bisect_left(leaf.keys, key)
        return leaf.values[i] if i < len(leaf.keys) and leaf.keys[i] == key else None

    def range_search(self, low, high):
        """All (key, value) with low <= key <= high, following leaf links."""
        _, leaf = self._descend(low)
        result = []
        while leaf:
            for key, value in zip(leaf.keys, leaf.values):
                if key > high:
                    return result
                if key >= low:
                    result.append((key, value))
            leaf = leaf.next
        return result

    def insert(self, key, value):
        path, node = self._descend(key)
        i = bisect_left(node.keys, key)
        if i < len(node.keys) and node.keys[i] == key:
            node.values[i] = value
            return
        node.keys.insert(i, key)
        node.values.insert(i, value)
        while len(node.keys) > self.max_keys:
            separator, right = self._split(node)
            if path:
                parent, i = path.pop()
            else:
                parent, i = Node(leaf=False), 0
                parent.values = [node]
                self.root = parent
            parent.keys.insert(i, separator)
            parent.values.insert(i + 1, right)
            node = parent

    def _split(self, node):
        right = Node(node.leaf)
        middle = len(node.keys) // 2
        separator = node.keys[middle]
        if node.leaf:  # the separator is copied up
            right.keys, right.values = node.keys[middle:], node.values[middle:]
            del node.keys[middle:], node.values[middle:]
            right.next, node.next = node.next, right
        else:  # the separator moves up
            right.keys = node.keys[middle + 1 :]
            right.values = node.values[middle + 1 :]
            del node.keys[middle:], node.values[middle + 1 :]
        return separator, right

    def delete(self, key):
        path, node = self._descend(key)
        i = bisect_left(node.keys, key)
        if i == len(node.keys) or node.keys[i] != key:
            return False
        del node.keys[i], node.values[i]
        while path and len(node.keys) < self.min_keys(node):
            parent, i = path.pop()
            self._refill(parent, i)
            node = parent
        if not self.root.leaf and not self.root.keys:
            self.root = self.root.values[0]
        return True

    def _refill(self, parent, i):
        """Child i is one key short: borrow from a sibling, or merge with one."""
        node = parent.values[i]
        left = parent.values[i - 1] if i > 0 else None
        right = parent.values[i + 1] if i + 1 < len(parent.values) else None
        if left and len(left.keys) > self.min_keys(left):
            node.values.insert(0, left.values.pop())
            if node.leaf:
                node.keys.insert(0, left.keys.pop())
                parent.keys[i - 1] = node.keys[0]
            else:  # rotate through the parent
                node.keys.insert(0, parent.keys[i - 1])
                parent.keys[i - 1] = left.keys.pop()
        elif right and len(right.keys) > self.min_keys(right):
            node.values.append(right.values.pop(0))
            if node.leaf:
                node.keys.append(right.keys.pop(0))
                parent.keys[i] = right.keys[0]
            else:
                node.keys.append(parent.keys[i])
                parent.keys[i] = right.keys.pop(0)
        else:
            if left:
                i, node, right = i - 1, left, node
            separator = parent.keys.pop(i)
            del parent.values[i + 1]
            if node.leaf:
                node.next = right.next
            else:
                node.keys.append(separator)
            node.keys += right.keys
            node.values += right.values


class BloomFilter:
    """No false negatives; about 1% false positives at 10 bits per key, 7 hashes."""

    def __init__(self, keys, bits_per_key=10, hashes=7):
        self.size = max(64, len(keys) * bits_per_key)
        self.hashes = hashes
        self.bits = bytearray((self.size + 7) // 8)
        for key in keys:
            for bit in self._positions(key):
                self.bits[bit // 8] |= 1 << (bit % 8)

    def _positions(self, key):
        digest = hashlib.sha256(key.encode()).digest()
        a = int.from_bytes(digest[:8], "big")
        b = int.from_bytes(digest[8:16], "big") | 1
        return [(a + i * b) % self.size for i in range(self.hashes)]

    def might_contain(self, key):
        return all(self.bits[b // 8] >> (b % 8) & 1 for b in self._positions(key))


TOMBSTONE = object()  # marks a deleted key until compaction drops it


class SortedRun:
    """Immutable sorted run, the in-memory stand-in for an SSTable file."""

    def __init__(self, items):
        self.keys = [key for key, _ in items]
        self.values = [value for _, value in items]
        self.bloom = BloomFilter(self.keys)  # tombstones included: they must be found

    def get(self, key):
        """The stored value or TOMBSTONE; None if the run lacks the key."""
        if not self.bloom.might_contain(key):
            return None
        i = bisect_left(self.keys, key)
        return self.values[i] if i < len(self.keys) and self.keys[i] == key else None

    def scan(self, low, high):
        a, b = bisect_left(self.keys, low), bisect_right(self.keys, high)
        return zip(self.keys[a:b], self.values[a:b])


class LSMTree:
    """Memtable plus sorted runs with size-tiered compaction: when a level holds
    `fanout` runs, they are merged into one run on the next level."""

    def __init__(self, memtable_entries=64, fanout=4):
        self.memtable_entries = memtable_entries
        self.fanout = fanout
        self.memtable = {}
        self.levels = []  # levels[0] holds the newest data; in a level, newest last

    def put(self, key, value):
        """Store a value (anything but None, which means absent in results)."""
        self.memtable[key] = value
        if len(self.memtable) >= self.memtable_entries:
            self.flush()

    def delete(self, key):
        self.put(key, TOMBSTONE)

    def _runs_newest_first(self):
        for level in self.levels:
            yield from reversed(level)

    def get(self, key):
        value = self.memtable.get(key)
        if value is None:
            for run in self._runs_newest_first():
                value = run.get(key)
                if value is not None:
                    break  # the newest version wins, even if it is a tombstone
        return None if value is TOMBSTONE else value

    def range_scan(self, low, high):
        merged = {}
        for run in reversed(list(self._runs_newest_first())):  # oldest first
            merged.update(run.scan(low, high))
        merged.update((k, v) for k, v in self.memtable.items() if low <= k <= high)
        return sorted((k, v) for k, v in merged.items() if v is not TOMBSTONE)

    def flush(self):
        if self.memtable:
            self._add_run(0, SortedRun(sorted(self.memtable.items(), key=lambda kv: kv[0])))
            self.memtable = {}

    def _add_run(self, depth, run):
        if depth == len(self.levels):
            self.levels.append([])
        self.levels[depth].append(run)
        if len(self.levels[depth]) < self.fanout:
            return
        merged = {}
        for old in self.levels[depth]:  # oldest first, so newer versions overwrite
            merged.update(zip(old.keys, old.values))
        if not any(self.levels[depth + 1 :]):
            # Nothing older remains below, so tombstones have done their job.
            merged = {k: v for k, v in merged.items() if v is not TOMBSTONE}
        self.levels[depth] = []
        if merged:
            self._add_run(
                depth + 1, SortedRun(sorted(merged.items(), key=lambda kv: kv[0]))
            )


def demonstrate_pages():
    with tempfile.TemporaryDirectory() as folder:
        page_file = PageFile(os.path.join(folder, "pages.db"))
        pool = BufferPool(2, page_file)
        page_ids = [page_file.allocate() for _ in range(3)]
        page = pool.fetch(page_ids[0])
        slot = page.insert(b"Ada Lovelace")
        pool.unpin(page_ids[0], dirty=True)
        for page_id in page_ids[1:]:  # the third page evicts and writes the first
            pool.fetch(page_id)
            pool.unpin(page_id)
        print("cached pages:", list(pool.pages))
        print("read back:", pool.fetch(page_ids[0]).get(slot))
        page_file.close()


def demonstrate_btree():
    tree = BPlusTree(max_keys=4)
    for key in random.Random(1).sample(range(1, 21), 20):
        tree.insert(key, f"row {key}")
    tree.delete(10)
    print("search 9:", tree.search(9), "| search 10:", tree.search(10))
    print("range 8..12:", [key for key, _ in tree.range_search(8, 12)])


def demonstrate_lsm():
    tree = LSMTree(memtable_entries=8, fanout=3)
    for i in range(100):
        tree.put(f"key{i:03d}", i)
    tree.put("key050", "updated")
    tree.delete("key051")
    tree.flush()
    print("runs per level:", [len(level) for level in tree.levels])
    print("range:", tree.range_scan("key049", "key052"))


if __name__ == "__main__":
    demonstrate_pages()
    demonstrate_btree()
    demonstrate_lsm()
