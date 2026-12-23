"""
A model of Git's "files" reference backend: loose refs, packed-refs, symbolic
refs, reflogs and ref transactions. Real Git can read the files it writes.

A transaction works in the steps Git uses: create `<ref>.lock` for every ref
(failing if one exists), check the expected old values, then rename each lock into
place. A failed check changes nothing. A crash part-way through the renames can
leave some refs updated and others not, which the reftable backend avoids.

Not modelled: worktrees, ref-name validation, peeled tags in packed-refs, following
a symbolic ref on update (updating HEAD detaches it), retrying a lock, and fsync.
"""

import os
import tempfile
import time
from typing import Dict, List, NamedTuple, Optional

ZERO = "0" * 40  # "no such ref", as in reflogs and `git update-ref`


class RefError(Exception):
    """The transaction was refused; no ref has changed."""


class RefUpdate(NamedTuple):
    name: str
    new: str  # ZERO deletes the ref
    old: Optional[str]  # None: do not check; ZERO: the ref must not exist
    message: str


class RefStore:
    def __init__(self, git_dir: str, identity: str = "Jane Dev <jane@example.com>"):
        self.git_dir = git_dir
        self.identity = identity
        self.packed_path = os.path.join(git_dir, "packed-refs")

    def _path(self, *parts: str) -> str:
        return os.path.normpath(os.path.join(self.git_dir, *parts))

    # Reading

    def _read_loose(self, name: str) -> Optional[str]:
        try:
            with open(self._path(name), encoding="utf-8") as f:
                return f.read().strip()
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
            return None
        except PermissionError:  # what Windows raises for a directory
            return None

    def _read_packed(self) -> Dict[str, str]:
        refs = {}
        if os.path.exists(self.packed_path):
            with open(self.packed_path, encoding="utf-8") as f:
                for line in f:
                    if line[0] not in "#^":  # header; peeled value of a tag
                        oid, name = line.rstrip("\n").split(" ", 1)
                        refs[name] = oid
        return refs

    def symbolic_target(self, name: str) -> Optional[str]:
        """The ref that a symbolic ref such as HEAD points to."""
        value = self._read_loose(name) or ""
        return value[5:] if value.startswith("ref: ") else None

    def read(self, name: str) -> Optional[str]:
        """Resolve a ref to an object ID. A loose value overrides a packed one."""
        target = self.symbolic_target(name)
        if target:
            return self.read(target)
        return self._read_loose(name) or self._read_packed().get(name)

    def refs(self) -> Dict[str, str]:
        """Every ref under refs/ with its object ID."""
        refs = self._read_packed()
        for root, _, files in os.walk(self._path("refs")):
            for file in files:
                if not file.endswith(".lock"):
                    path = os.path.relpath(os.path.join(root, file), self.git_dir)
                    name = path.replace(os.sep, "/")
                    oid = self.read(name)
                    if oid:
                        refs[name] = oid
        return dict(sorted(refs.items()))

    # Writing

    def _lock(self, name: str) -> str:
        """Create `<name>.lock`. O_EXCL makes creating it the mutual exclusion."""
        path = self._path(name + ".lock")
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except OSError as error:
            raise RefError(f"cannot lock {name}: {error.strerror}") from error
        return path

    @staticmethod
    def _write(path: str, text: str, mode: str = "w") -> None:
        with open(path, mode, encoding="utf-8", newline="\n") as f:
            f.write(text)

    def _write_packed(self, refs: Dict[str, str], lock: str) -> None:
        lines = ["# pack-refs with: sorted \n"]
        lines += [f"{oid} {name}\n" for name, oid in sorted(refs.items())]
        self._write(lock, "".join(lines))
        os.replace(lock, self.packed_path)

    def set_symbolic(self, name: str, target: str) -> None:
        lock = self._lock(name)
        self._write(lock, f"ref: {target}\n")
        os.replace(lock, self._path(name))

    def _log(self, name: str, old: str, new: str, message: str) -> None:
        path = self._path("logs", name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        entry = f"{old} {new} {self.identity} {int(time.time())} +0000\t{message}\n"
        self._write(path, entry, "a")

    def transaction(self) -> "RefTransaction":
        return RefTransaction(self)

    def pack(self) -> None:
        """Move loose refs into packed-refs, like `git pack-refs --all`."""
        lock = self._lock("packed-refs")
        refs = {n: oid for n, oid in self.refs().items() if not self.symbolic_target(n)}
        self._write_packed(refs, lock)
        for name, oid in refs.items():
            ref_lock = self._lock(name)
            if self._read_loose(name) == oid:  # not moved since it was read
                os.unlink(self._path(name))
            os.unlink(ref_lock)
            self._remove_empty_dirs(self._path(name))

    def _remove_empty_dirs(self, path: str) -> None:
        """Remove what a deleted ref leaves, so `topic` can replace `topic/a`."""
        directory = os.path.dirname(path)
        keep = {self._path(name) for name in (".", "refs", "logs")}
        while directory not in keep:
            try:
                os.rmdir(directory)
            except OSError:
                return
            directory = os.path.dirname(directory)


class RefTransaction:
    """Queue updates, then `commit()` them together."""

    def __init__(self, store: RefStore):
        self.store = store
        self.updates: List[RefUpdate] = []

    def update(
        self, name: str, new: str, old: Optional[str] = None, message: str = ""
    ) -> None:
        self.updates.append(RefUpdate(name, new, old, message))

    def delete(self, name: str, old: Optional[str] = None) -> None:
        self.updates.append(RefUpdate(name, ZERO, old, ""))

    def commit(self) -> None:
        store = self.store
        locks: Dict[str, str] = {}
        packed_lock = ""
        try:
            # 1. Lock every ref. Naming a ref twice fails here, as it does in Git.
            for update in self.updates:
                locks[update.name] = store._lock(update.name)
            deletions = {u.name for u in self.updates if u.new == ZERO}
            packed_lock = store._lock("packed-refs") if deletions else ""

            # 2. Verify the expected old values. `topic` and `topic/a` cannot
            #    coexist, because one name would be both a file and a directory.
            before = {name: store.read(name) or ZERO for name in locks}
            names = set(store.refs()) | {update.name for update in self.updates}
            for name, new, old, _ in self.updates:
                if old is not None and old != before[name]:
                    raise RefError(f"{name} is at {before[name]}, not {old}")
                for other in names if new != ZERO else ():
                    if other.startswith(name + "/") or name.startswith(other + "/"):
                        raise RefError(f"{name} conflicts with {other}")

            # 3. Write the new values into the lock files.
            for update in self.updates:
                if update.new != ZERO:
                    store._write(locks[update.name], update.new + "\n")

            # 4. Deletions leave packed-refs first. Removing the loose file first
            #    would briefly bring an old packed value back to life.
            packed = store._read_packed()
            if deletions & set(packed):
                kept = {n: oid for n, oid in packed.items() if n not in deletions}
                store._write_packed(kept, packed_lock)

            head = store.symbolic_target("HEAD")
            for name, new, _, message in self.updates:
                path, log = store._path(name), store._path("logs", name)
                if new == ZERO:
                    for stale in (path, log):
                        if os.path.exists(stale):
                            os.unlink(stale)
                        store._remove_empty_dirs(stale)
                else:
                    os.replace(locks[name], path)
                    store._log(name, before[name], new, message)
                    if name == head:
                        store._log("HEAD", before[name], new, message)
        finally:
            for lock in filter(None, [*locks.values(), packed_lock]):
                if os.path.exists(lock):
                    os.unlink(lock)
                store._remove_empty_dirs(lock)


def demo() -> None:
    a, b, c = "a" * 40, "b" * 40, "c" * 40
    with tempfile.TemporaryDirectory() as git_dir:
        store = RefStore(git_dir)
        store.set_symbolic("HEAD", "refs/heads/main")

        txn = store.transaction()
        txn.update("refs/heads/main", a, old=ZERO, message="create")
        txn.update("refs/heads/topic", b, old=ZERO, message="create")
        txn.commit()
        store.pack()

        # One stale expectation stops the whole transaction.
        txn = store.transaction()
        txn.update("refs/heads/main", c, old=a, message="advance")
        txn.update("refs/heads/topic", c, old=a, message="advance")
        try:
            txn.commit()
        except RefError as error:
            print("refused:", error)
        print("HEAD is still", store.read("HEAD")[:7])

        txn = store.transaction()
        txn.update("refs/heads/main", c, old=a, message="advance")
        txn.delete("refs/heads/topic", old=b)
        txn.commit()
        print("refs now:", {name: oid[:7] for name, oid in store.refs().items()})


if __name__ == "__main__":
    demo()
