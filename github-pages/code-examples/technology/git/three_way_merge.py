"""
A line-based three-way merge that follows the rules of Git's own (xdiff/xmerge.c).

Both sides are diffed against the merge base. Changes that do not touch are
applied; overlapping or directly adjacent changes conflict, unless both sides made
exactly the same one. The output matches `git merge-file --diff3` whenever the two
programs align the lines the same way. Files with many repeated lines can be
aligned in more than one equally short way, and the results can then differ.
"""

from typing import List, NamedTuple, Tuple


class Hunk(NamedTuple):
    """base[base_start:base_end] was replaced by side[side_start:side_end]."""

    base_start: int
    base_end: int
    side_start: int
    side_end: int


class Conflict(NamedTuple):
    base_line: int  # 0-based position in the base file
    base: List[str]
    ours: List[str]
    theirs: List[str]


def diff(base: List[str], side: List[str]) -> List[Hunk]:
    """Shortest line diff, from a longest-common-subsequence table (O(N*M))."""
    n, m = len(base), len(side)
    lcs = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if base[i] == side[j]:
                lcs[i][j] = lcs[i + 1][j + 1] + 1
            else:
                lcs[i][j] = max(lcs[i + 1][j], lcs[i][j + 1])

    hunks = []
    i = j = 0
    while i < n or j < m:
        if i < n and j < m and base[i] == side[j]:
            i, j = i + 1, j + 1
            continue
        start_i, start_j = i, j
        while (i < n or j < m) and not (i < n and j < m and base[i] == side[j]):
            if j == m or (i < n and lcs[i + 1][j] >= lcs[i][j + 1]):
                i += 1
            else:
                j += 1
        hunks.append(Hunk(start_i, i, start_j, j))
    return hunks


def _side_text(
    hunks: List[Hunk], side: List[str], start: int, end: int, shift: int
) -> List[str]:
    """What one side has in place of base[start:end].

    `shift` is the side's line offset from the base just before `start`.
    """
    if not hunks:
        return side[start + shift : end + shift]
    first, last = hunks[0], hunks[-1]
    before = first.base_start - start
    after = end - last.base_end
    return side[first.side_start - before : last.side_end + after]


def merge(
    base: List[str], ours: List[str], theirs: List[str]
) -> Tuple[List[str], List[Conflict]]:
    """Merge two edited versions of `base`; lines keep their newlines.

    Returns the merged lines, with conflict markers, and the conflicts.
    """
    queue_a, queue_b = diff(base, ours), diff(base, theirs)
    shift_a = shift_b = 0
    merged: List[str] = []
    conflicts: List[Conflict] = []
    position = 0

    while queue_a or queue_b:
        # Collect every hunk, from either side, that overlaps or touches.
        start = min(queue[0].base_start for queue in (queue_a, queue_b) if queue)
        end = start
        group_a: List[Hunk] = []
        group_b: List[Hunk] = []
        grew = True
        while grew:
            grew = False
            for queue, group in ((queue_a, group_a), (queue_b, group_b)):
                while queue and queue[0].base_start <= end:
                    hunk = queue.pop(0)
                    group.append(hunk)
                    end = max(end, hunk.base_end)
                    grew = True

        merged += base[position:start]
        text_a = _side_text(group_a, ours, start, end, shift_a)
        text_b = _side_text(group_b, theirs, start, end, shift_b)
        if not group_b or text_a == text_b:
            merged += text_a
        elif not group_a:
            merged += text_b
        else:
            conflicts.append(Conflict(start, base[start:end], text_a, text_b))
            merged += ["<<<<<<< ours\n", *text_a]
            merged += ["||||||| base\n", *base[start:end]]
            merged += ["=======\n", *text_b, ">>>>>>> theirs\n"]

        position = end
        if group_a:
            shift_a = group_a[-1].side_end - group_a[-1].base_end
        if group_b:
            shift_b = group_b[-1].side_end - group_b[-1].base_end

    return merged + base[position:], conflicts


def demo() -> None:
    """The seven-line example drawn on the Algorithms & Operations page."""

    def config(host="db1", port="5432", timeout="10", retries="3") -> List[str]:
        return [
            f"host = {host}\n",
            "user = app\n",
            f"port = {port}\n",
            "log = info\n",
            f"timeout = {timeout}\n",
            "ssl = on\n",
            f"retries = {retries}\n",
        ]

    merged, conflicts = merge(
        base=config(),
        ours=config(host="db2", port="6432", timeout="30"),
        theirs=config(port="6432", timeout="60", retries="5"),
    )
    print("".join(merged), end="")
    print(f"-- {len(conflicts)} conflict")


if __name__ == "__main__":
    demo()
