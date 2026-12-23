"""
Git's on-disk object formats: loose objects, packfiles, deltas and pack indexes.

Everything here interoperates with Git. `write_pack` produces a pack that
`git verify-pack` accepts and an index identical to the one `git index-pack`
builds, and `Pack` reads packs written by Git. SHA-1 repositories only.

The delta encoder shows the principle (match blocks of the base, copy what
matches, insert the rest) but is slower than Git's and picks no bases itself.
"""

import hashlib
import os
import struct
import tempfile
import zlib
from bisect import bisect_left
from typing import Dict, List, Optional, Tuple

COMMIT, TREE, BLOB, TAG, OFS_DELTA, REF_DELTA = 1, 2, 3, 4, 6, 7
TYPE_NAMES = {COMMIT: "commit", TREE: "tree", BLOB: "blob", TAG: "tag"}
TYPE_CODES = {name: code for code, name in TYPE_NAMES.items()}


def _with_header(kind: str, content: bytes) -> bytes:
    return f"{kind} {len(content)}\0".encode() + content


def object_id(kind: str, content: bytes) -> str:
    return hashlib.sha1(_with_header(kind, content)).hexdigest()


# Loose objects


class LooseStore:
    """One zlib-compressed file per object: objects/<2 hex digits>/<38>."""

    def __init__(self, objects_dir: str):
        self.objects_dir = objects_dir

    def _path(self, oid: str) -> str:
        return os.path.join(self.objects_dir, oid[:2], oid[2:])

    def write(self, kind: str, content: bytes) -> str:
        oid = object_id(kind, content)
        path = self._path(oid)
        if not os.path.exists(path):  # same ID, same content: nothing to do
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # Write under another name first, so no reader sees a partial object.
            fd, temporary = tempfile.mkstemp(dir=os.path.dirname(path))
            with os.fdopen(fd, "wb") as f:
                f.write(zlib.compress(_with_header(kind, content)))
            os.replace(temporary, path)
        return oid

    def read(self, oid: str) -> Tuple[str, bytes]:
        with open(self._path(oid), "rb") as f:
            raw = zlib.decompress(f.read())
        header, content = raw.split(b"\0", 1)
        kind, size = header.decode().split(" ")
        if len(content) != int(size) or hashlib.sha1(raw).hexdigest() != oid:
            raise ValueError(f"object {oid} is corrupt")
        return kind, content


# Deltas


def _encode_size(size: int) -> bytes:
    """Little-endian base 128: seven bits per byte, high bit means "more"."""
    out = bytearray()
    while size > 0x7F:
        out.append(size & 0x7F | 0x80)
        size >>= 7
    out.append(size)
    return bytes(out)


def _decode_size(data: bytes, pos: int) -> Tuple[int, int]:
    size = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        size |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return size, pos


def _copy_instruction(offset: int, size: int) -> bytes:
    """The low seven bits of the first byte say which argument bytes follow."""
    command, arguments = 0x80, bytearray()
    for bit in range(4):
        byte = offset >> (8 * bit) & 0xFF
        if byte:
            command |= 1 << bit
            arguments.append(byte)
    for bit in range(2):  # size 0x10000 is encoded as no size bytes at all
        byte = size >> (8 * bit) & 0xFF
        if byte:
            command |= 0x10 << bit
            arguments.append(byte)
    return bytes([command]) + bytes(arguments)


def make_delta(base: bytes, target: bytes, block: int = 16) -> bytes:
    """Encode `target` as copies from `base` plus literal inserts."""
    blocks: Dict[bytes, int] = {}
    for offset in range(0, len(base) - block + 1, block):
        blocks.setdefault(base[offset : offset + block], offset)

    out = bytearray(_encode_size(len(base)) + _encode_size(len(target)))
    literal = bytearray()

    def flush() -> None:
        for i in range(0, len(literal), 127):  # one insert carries 1-127 bytes
            chunk = literal[i : i + 127]
            out.append(len(chunk))
            out.extend(chunk)
        literal.clear()

    pos = 0
    while pos < len(target):
        start = blocks.get(target[pos : pos + block])
        if start is None:
            literal.append(target[pos])
            pos += 1
            continue
        end = start + block
        stop = pos + block
        while end < len(base) and stop < len(target) and base[end] == target[stop]:
            end, stop = end + 1, stop + 1
        # The match may begin before the block boundary: take bytes back.
        while literal and start > 0 and base[start - 1] == literal[-1]:
            literal.pop()
            start -= 1
        flush()
        while start < end:
            size = min(end - start, 0x10000)
            out += _copy_instruction(start, size)
            start += size
        pos = stop
    flush()
    return bytes(out)


def apply_delta(base: bytes, delta: bytes) -> bytes:
    base_size, pos = _decode_size(delta, 0)
    target_size, pos = _decode_size(delta, pos)
    if base_size != len(base):
        raise ValueError("delta was made for a different base")
    out = bytearray()
    while pos < len(delta):
        command = delta[pos]
        pos += 1
        if command & 0x80:  # copy from the base
            offset = size = 0
            for bit in range(4):
                if command & 1 << bit:
                    offset |= delta[pos] << (8 * bit)
                    pos += 1
            for bit in range(3):
                if command & 0x10 << bit:
                    size |= delta[pos] << (8 * bit)
                    pos += 1
            size = size or 0x10000
            out += base[offset : offset + size]
        elif command:  # insert the next `command` bytes
            out += delta[pos : pos + command]
            pos += command
        else:
            raise ValueError("delta instruction 0 is reserved")
    if len(out) != target_size:
        raise ValueError("delta produced the wrong size")
    return bytes(out)


# Packfiles


def _entry_header(code: int, size: int) -> bytes:
    """Three type bits and four size bits, then seven size bits per byte."""
    first, rest = code << 4 | size & 0x0F, size >> 4
    if not rest:
        return bytes([first])
    return bytes([first | 0x80]) + _encode_size(rest)


def _encode_offset(distance: int) -> bytes:
    """How far back an OFS_DELTA base starts. Big-endian, unlike the sizes."""
    out = [distance & 0x7F]
    distance >>= 7
    while distance:
        distance -= 1  # each extra byte adds one, so no value has two encodings
        out.append(distance & 0x7F | 0x80)
        distance >>= 7
    return bytes(reversed(out))


class PackEntry:
    """An object to pack, optionally as a delta against an earlier entry."""

    def __init__(self, kind: str, content: bytes, base: Optional["PackEntry"] = None):
        self.kind, self.content, self.base = kind, content, base
        self.oid = object_id(kind, content)


def write_pack(path: str, entries: List[PackEntry]) -> None:
    """Write `path` (a .pack) and its version 2 index next to it."""
    pack = bytearray(b"PACK" + struct.pack(">II", 2, len(entries)))
    offsets: Dict[str, int] = {}
    checksums: Dict[str, int] = {}
    for entry in entries:
        start = len(pack)
        if entry.base:
            data = make_delta(entry.base.content, entry.content)
            pack += _entry_header(OFS_DELTA, len(data))
            pack += _encode_offset(start - offsets[entry.base.oid])
        else:
            data = entry.content
            pack += _entry_header(TYPE_CODES[entry.kind], len(data))
        pack += zlib.compress(data)
        offsets[entry.oid] = start
        checksums[entry.oid] = zlib.crc32(pack[start:])
    pack_checksum = hashlib.sha1(pack).digest()

    names = sorted(offsets)
    index = bytearray(b"\377tOc" + struct.pack(">I", 2))
    for byte in range(256):  # fan-out: how many IDs start with a byte <= this one
        index += struct.pack(">I", bisect_left(names, f"{byte + 1:02x}")
                             if byte < 255 else len(names))  # fmt: skip
    index += b"".join(bytes.fromhex(name) for name in names)
    index += b"".join(struct.pack(">I", checksums[name]) for name in names)
    # Offsets of 2 GiB and more need a further table, which is not written here.
    index += b"".join(struct.pack(">I", offsets[name]) for name in names)
    index += pack_checksum
    index += hashlib.sha1(index).digest()

    with open(path, "wb") as f:
        f.write(pack + pack_checksum)
    with open(path[: -len(".pack")] + ".idx", "wb") as f:
        f.write(index)


class PackIndex:
    """Looks up an object's pack offset in a version 2 .idx file."""

    def __init__(self, path: str):
        with open(path, "rb") as f:
            self.data = f.read()
        if self.data[:8] != b"\377tOc\0\0\0\2":
            raise ValueError("not a version 2 pack index")
        self.fanout = struct.unpack(">256I", self.data[8 : 8 + 1024])
        self.count = self.fanout[255]
        self.names = 8 + 1024  # where each table starts
        self.offsets = self.names + (20 + 4) * self.count  # after the CRC32 table
        self.large_offsets = self.offsets + 4 * self.count

    def name(self, i: int) -> bytes:
        return self.data[self.names + 20 * i : self.names + 20 * (i + 1)]

    def find(self, oid: str) -> Optional[int]:
        """Fan-out lookup on the first byte, then binary search in that slice."""
        key = bytes.fromhex(oid)
        low = self.fanout[key[0] - 1] if key[0] else 0
        high = self.fanout[key[0]]
        while low < high:
            middle = (low + high) // 2
            if self.name(middle) < key:
                low = middle + 1
            else:
                high = middle
        if low == self.fanout[key[0]] or self.name(low) != key:
            return None
        (offset,) = struct.unpack_from(">I", self.data, self.offsets + 4 * low)
        if offset & 0x80000000:  # an index into the table of 8-byte offsets
            position = self.large_offsets + 8 * (offset & 0x7FFFFFFF)
            (offset,) = struct.unpack_from(">Q", self.data, position)
        return offset


class Pack:
    """Reads objects from a .pack through its .idx. Loads the file into memory."""

    def __init__(self, path: str):
        with open(path, "rb") as f:
            self.data = f.read()
        self.index = PackIndex(path[: -len(".pack")] + ".idx")
        signature, version, self.count = struct.unpack(">4sII", self.data[:12])
        if signature != b"PACK" or version not in (2, 3):
            raise ValueError("not a version 2 or 3 pack")

    def read(self, oid: str) -> Tuple[str, bytes]:
        offset = self.index.find(oid)
        if offset is None:
            raise KeyError(oid)
        return self.read_at(offset)

    def read_at(self, start: int) -> Tuple[str, bytes]:
        pos = start
        byte = self.data[pos]
        pos += 1
        code, size = byte >> 4 & 7, byte & 0x0F
        if byte & 0x80:
            rest, pos = _decode_size(self.data, pos)
            size |= rest << 4

        base = None
        if code == OFS_DELTA:
            byte = self.data[pos]
            pos += 1
            distance = byte & 0x7F
            while byte & 0x80:
                byte = self.data[pos]
                pos += 1
                distance = (distance + 1) << 7 | byte & 0x7F
            base = self.read_at(start - distance)
        elif code == REF_DELTA:
            base = self.read(self.data[pos : pos + 20].hex())
            pos += 20

        content = zlib.decompressobj().decompress(
            memoryview(self.data)[pos:], size or 1
        )
        if len(content) != size:
            raise ValueError(f"pack entry at {start} is corrupt")
        if base:
            kind, base_content = base  # a delta has the type of its base
            return kind, apply_delta(base_content, content)
        return TYPE_NAMES[code], content


def demo() -> None:
    with tempfile.TemporaryDirectory() as directory:
        store = LooseStore(directory)
        oid = store.write("blob", b"hello\n")
        print(oid, store.read(oid))

        # Two versions of a file: the old one is stored as a delta on the new one.
        lines = [f"line {i}: some text that does not change\n" for i in range(180)]
        old = PackEntry("blob", "".join(lines).encode())
        lines[110] = "line 110: this one did\n"
        new = PackEntry("blob", "".join(lines).encode())
        old.base = new

        path = os.path.join(directory, "demo.pack")
        write_pack(path, [new, old])
        pack = Pack(path)
        assert pack.read(old.oid) == ("blob", old.content)
        assert pack.read(new.oid) == ("blob", new.content)
        delta = make_delta(new.content, old.content)
        print(f"{len(old.content)}-byte version stored as a {len(delta)}-byte delta")


if __name__ == "__main__":
    demo()
