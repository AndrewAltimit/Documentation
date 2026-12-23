"""
Carving artifacts out of a raw memory or disk image.

Finds text, network indicators, registry hive headers and NTFS file records by
their byte signatures, without a list of processes or a file system. That is
useful on fragments and damaged images. To see processes, handles or injected
code, use Volatility 3, which knows the structure layouts of each Windows build.

Work on a copy, and record the image's hash first. Standard library only:

    python memory_forensics.py image.raw
"""

import math
import re
import struct
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone


def filetime_to_utc(value):
    """Windows FILETIME: 100 ns ticks since 1601-01-01 UTC. None if unset or absurd."""
    if value == 0:
        return None
    try:
        return datetime(1601, 1, 1, tzinfo=timezone.utc) + timedelta(
            microseconds=value // 10
        )
    except OverflowError:
        return None


class MemoryForensics:
    """Signature-based carving over a bytes-like image"""

    NETWORK_PATTERNS = {
        "ipv4": rb"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])",
        "url": rb'https?://[^\s\x00-\x1f\x7f-\xff<>"{}|\\^`\[\]]+',
        "email": rb"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    }

    def __init__(self, memory_dump):
        self.memory = bytes(memory_dump)

    @staticmethod
    def calculate_entropy(data):
        """Shannon entropy in bits per byte

        Close to 8 over a few kilobytes means compressed, encrypted or random
        data. It cannot tell those three apart.
        """
        size = len(data)
        return sum(n / size * math.log2(size / n) for n in Counter(data).values())

    def extract_strings(self, min_length=4):
        """ASCII and UTF-16LE strings, like `strings -a` and `strings -el`"""
        count = str(min_length).encode()
        patterns = {
            "ascii": rb"[\t\x20-\x7e]{" + count + rb",}",
            "utf-16le": rb"(?:[\t\x20-\x7e]\x00){" + count + rb",}",
        }
        return [
            {
                "offset": match.start(),
                "string": match.group().decode(encoding),
                "encoding": encoding,
            }
            for encoding, pattern in patterns.items()
            for match in re.finditer(pattern, self.memory)
        ]

    def find_network_artifacts(self):
        """Addresses, URLs and e-mail addresses stored as ASCII

        These are leads, not connections: a version number such as 10.0.0.1
        looks like an address.
        """
        artifacts = {}
        for kind, pattern in self.NETWORK_PATTERNS.items():
            found = [
                {"value": match.group().decode("ascii"), "offset": match.start()}
                for match in re.finditer(pattern, self.memory)
            ]
            if kind == "ipv4":
                found = [
                    item
                    for item in found
                    if all(int(octet) <= 255 for octet in item["value"].split("."))
                ]
            artifacts[kind] = found
        return artifacts

    def find_registry_hives(self, step=0x1000):
        """Registry hive base blocks ("regf"). Use step=512 for a disk image."""
        hives = []
        for offset in range(0, len(self.memory) - 0x70 + 1, step):
            if self.memory[offset : offset + 4] != b"regf":
                continue
            seq1, seq2, written, major, minor = struct.unpack_from(
                "<IIQII", self.memory, offset + 4
            )
            name = self.memory[offset + 48 : offset + 112]
            hives.append(
                {
                    "offset": offset,
                    # Unequal sequence numbers: a write was in progress
                    "clean": seq1 == seq2,
                    "last_written": filetime_to_utc(written),
                    "version": f"{major}.{minor}",
                    # The last 32 characters of the path, if it was recorded
                    "name": name.decode("utf-16le", "ignore").split("\x00")[0],
                }
            )
        return hives

    def find_mft_entries(self, step=1024):
        """NTFS file records ("FILE") with their $STANDARD_INFORMATION times"""
        entries = []
        for offset in range(0, len(self.memory) - 1024 + 1, step):
            if self.memory[offset : offset + 4] == b"FILE":
                entry = self._parse_mft_entry(offset)
                if entry:
                    entries.append(entry)
        return entries

    def _parse_mft_entry(self, offset):
        record = self.memory[offset : offset + 1024]
        sequence, links, attribute, flags = struct.unpack_from("<4H", record, 16)
        entry = {
            "offset": offset,
            "record": struct.unpack_from("<I", record, 44)[0],
            "sequence": sequence,
            "link_count": links,
            "in_use": bool(flags & 1),
            "directory": bool(flags & 2),
        }
        while attribute + 24 <= len(record):
            kind, length = struct.unpack_from("<II", record, attribute)
            if kind == 0xFFFFFFFF:
                break
            if length < 24:
                return None  # Damaged record: the walk would never end
            if kind == 0x10:  # $STANDARD_INFORMATION, always resident
                start = attribute + struct.unpack_from("<H", record, attribute + 20)[0]
                if start + 32 > len(record):
                    return None
                times = struct.unpack_from("<4Q", record, start)
                names = ("created", "modified", "record_changed", "accessed")
                entry.update(zip(names, map(filetime_to_utc, times)))
                break
            attribute += length
        return entry

    def timeline(self):
        """File and hive times in order

        $STANDARD_INFORMATION times can be set by any program, so compare them
        with other sources before relying on them.
        """
        events = [
            (hive["last_written"], "hive written", hive["name"] or hex(hive["offset"]))
            for hive in self.find_registry_hives()
        ]
        for entry in self.find_mft_entries():
            for kind in ("created", "modified", "record_changed", "accessed"):
                events.append(
                    (entry.get(kind), f"file {kind}", f"MFT record {entry['record']}")
                )
        return sorted(event for event in events if event[0] is not None)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python memory_forensics.py IMAGE")
    with open(sys.argv[1], "rb") as image:  # Reads the whole image into memory
        carver = MemoryForensics(image.read())
    for kind, items in carver.find_network_artifacts().items():
        print(f"{kind}: {len(items)} found")
        for value, count in Counter(i["value"] for i in items).most_common(10):
            print(f"  {count:6}  {value}")
    for when, what, detail in carver.timeline():
        print(when.isoformat(timespec="seconds"), what, detail)
