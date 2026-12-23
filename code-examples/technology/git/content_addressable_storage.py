"""
Git's object model in memory: blobs, trees, commits and tags named by their hash.

Every ID computed here is the ID Git itself gives to the same object. The module
also models the commit graph: ancestry, merge bases and topological order.
"""

import hashlib
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


def object_id(kind: str, content: bytes, algorithm: str = "sha1") -> str:
    """Hash "<type> <size>\\0<content>", as `git hash-object -t <type>` does."""
    header = f"{kind} {len(content)}\0".encode()
    return hashlib.new(algorithm, header + content).hexdigest()


class Tree:
    """One directory level: a sorted list of (mode, name, object ID)."""

    def __init__(self) -> None:
        self.entries: List[Tuple[str, str, str]] = []

    def add(self, mode: str, name: str, oid: str) -> None:
        # `git cat-file -p` prints directories as 040000, but 40000 is stored.
        self.entries.append((mode.lstrip("0"), name, oid))

    def encode(self) -> bytes:
        # Git compares names as bytes, and a directory as if it ended in "/",
        # so "lib.c" comes before the directory "lib" but "lib0" comes after it.
        def key(entry: Tuple[str, str, str]) -> bytes:
            mode, name, _ = entry
            return name.encode() + (b"/" if mode == "40000" else b"")

        return b"".join(
            f"{mode} {name}\0".encode() + bytes.fromhex(oid)
            for mode, name, oid in sorted(self.entries, key=key)
        )

    @property
    def oid(self) -> str:
        return object_id("tree", self.encode())


@dataclass
class Commit:
    """A snapshot (tree) plus its place in history (parents)."""

    tree: str
    author: str  # "Name <email> <unix time> <utc offset>"
    message: str  # Git's porcelain always ends this with a newline
    parents: List[str] = field(default_factory=list)
    committer: Optional[str] = None  # defaults to the author

    def encode(self) -> bytes:
        lines = [f"tree {self.tree}"]
        lines += [f"parent {parent}" for parent in self.parents]
        lines += [f"author {self.author}", f"committer {self.committer or self.author}"]
        return ("\n".join(lines) + "\n\n" + self.message).encode()

    @property
    def oid(self) -> str:
        return object_id("commit", self.encode())


@dataclass
class Tag:
    """An annotated tag: a named pointer to another object."""

    target: str
    name: str
    tagger: str
    message: str
    target_type: str = "commit"

    def encode(self) -> bytes:
        return (
            f"object {self.target}\ntype {self.target_type}\ntag {self.name}\n"
            f"tagger {self.tagger}\n\n{self.message}"
        ).encode()

    @property
    def oid(self) -> str:
        return object_id("tag", self.encode())


class CommitGraph:
    """The directed acyclic graph formed by commits and their parents."""

    def __init__(self) -> None:
        self.parents: Dict[str, List[str]] = {}

    def add(self, oid: str, parents: List[str]) -> str:
        self.parents[oid] = list(parents)
        return oid

    def ancestors(self, oid: str) -> Set[str]:
        """Every commit reachable from `oid`, including itself."""
        seen: Set[str] = set()
        queue = deque([oid])
        while queue:
            current = queue.popleft()
            if current not in seen:
                seen.add(current)
                queue.extend(self.parents[current])
        return seen

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        return ancestor in self.ancestors(descendant)

    def merge_bases(self, a: str, b: str) -> List[str]:
        """The common ancestors that no other common ancestor descends from.

        The same set as `git merge-base --all a b`. Git finds it with one walk
        ordered by generation number; this version favours clarity over speed.
        """
        common = self.ancestors(a) & self.ancestors(b)
        hidden: Set[str] = set()
        for commit in common:
            hidden |= self.ancestors(commit) - {commit}
        return sorted(common - hidden)

    def topological_order(self) -> List[str]:
        """Parents before children, like `git rev-list --topo-order --reverse`."""
        children: Dict[str, List[str]] = {oid: [] for oid in self.parents}
        waiting = {oid: len(parents) for oid, parents in self.parents.items()}
        for oid, parents in self.parents.items():
            for parent in parents:
                children[parent].append(oid)

        queue = deque(oid for oid, count in waiting.items() if count == 0)
        order = []
        while queue:
            current = queue.popleft()
            order.append(current)
            for child in children[current]:
                waiting[child] -= 1
                if waiting[child] == 0:
                    queue.append(child)
        return order


def demo() -> None:
    """Rebuild the two-commit repository drawn on the Object Model page."""
    jane = "Jane Dev <jane@example.com>"

    def snapshot(code: bytes) -> str:
        src = Tree()
        src.add("100644", "main.py", object_id("blob", code))
        root = Tree()
        root.add("040000", "src", src.oid)
        root.add("100644", "greeting.txt", object_id("blob", b"hello\n"))
        root.add("100644", "README.md", object_id("blob", b"# Demo\n"))
        return root.oid

    first = Commit(
        snapshot(b'print("hi")\n'), f"{jane} 1758528000 +0200", "Add greeting\n"
    )
    second = Commit(
        snapshot(b'print("hello")\n'),
        f"{jane} 1758531600 +0200",
        "Say hello\n",
        parents=[first.oid],
    )
    tag = Tag(second.oid, "v1.0", f"{jane} 1758531600 +0200", "Release 1.0\n")
    print("first commit ", first.oid)
    print("second commit", second.oid)
    print("tag v1.0     ", tag.oid)

    # A criss-cross merge has two merge bases (the graph drawn on the
    # Algorithms & Operations page).
    graph = CommitGraph()
    for name, parents in [
        ("A", ""), ("B1", "A"), ("C1", "A"), ("M1", "B1 C1"), ("M2", "C1 B1"),
        ("ours", "M1"), ("theirs", "M2"),
    ]:  # fmt: skip
        graph.add(name, parents.split())
    print("merge bases  ", graph.merge_bases("ours", "theirs"))


if __name__ == "__main__":
    demo()
