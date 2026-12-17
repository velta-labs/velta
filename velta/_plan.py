"""Buffer lifetimes, first-fit arena layout and independent verification."""

from bisect import insort
from collections.abc import Sequence
from itertools import accumulate
from typing import get_args

from . import _ir as ops
from ._ir import Elementwise, Step


def lifetimes(
    plan: Sequence[Step], last_use: Sequence[int]
) -> tuple[list[int], list[int]]:
    """Map each value to its buffer's first value and track the last read per root."""
    roots = list(range(len(last_use)))
    end = list(last_use)
    n = len(last_use) - len(plan)
    for k, step in enumerate(plan):
        if step.fp32_output:
            continue  # A four-byte result cannot overwrite a BF16 operand.
        update = isinstance(step.op, ops.Update)
        if not step.view and not update and step.op not in get_args(Elementwise):
            continue
        for i, shape in zip(step.inputs, step.input_shapes):
            root = roots[i]
            # A later read of any alias, including a future reshape, blocks a write.
            if not step.view and root >= n and isinstance(plan[root - n].op, ops.Param):
                continue
            if update and i != step.inputs[0]:
                continue
            if step.view or (shape == step.output_shape and end[root] <= k):
                roots[n + k] = root
                end[root] = max(end[root], end[n + k])
                break
    return roots, end


def layout(
    roots: list[int],
    sizes: list[int],
    end: list[int],
    n: int,
    widths: list[int],
) -> tuple[tuple[int, ...], int]:
    """First fit in writer order. All sizes and offsets are element-aligned."""
    offsets: list[int] = []
    live: list[tuple[int, int, int]] = []
    arena = 0
    for i, size in enumerate(sizes):
        if roots[i] != i:
            offsets.append(offsets[roots[i]])
            continue
        # Inputs are all live before step zero.
        live = [span for span in live if span[2] >= max(-1, i - n)]
        alignment = widths[i]
        start = 0
        for lo, hi, _ in live:
            if start + size <= lo:
                break
            start = hi + (-hi % alignment)
        offsets.append(start)
        insort(live, (start, start + size, end[i]))
        arena = max(arena, start + size)
    return tuple(offsets), arena


def verify(plan, roots, sizes, last_use, offsets, arena) -> int:
    """Check a layout from per-value reads, independently of how it was chosen."""
    n = len(roots) - len(plan)
    # Before adding each alias, end[root] includes only earlier readers.
    end = [-1] * len(roots)
    for i, root in enumerate(roots):
        if offsets[i] < 0 or offsets[i] + sizes[i] > arena:
            raise ValueError(f"Value {i} outside scratch arena")
        if root != i:
            if (
                i < n
                or not 0 <= root < i
                or roots[root] != root
                or offsets[i] != offsets[root]
                or sizes[i] != sizes[root]
            ):
                raise ValueError(f"Value {i} detached from buffer {root}")
            if not plan[i - n].view and end[root] > i - n:
                raise ValueError(f"Value {i} overwrites a value read later")
        end[root] = max(end[root], last_use[i])

    # A sparse interval tree stores the last writer of each byte range.
    # Only the two boundaries of a write can split ranges (at most one
    # level per address bit). Fully covered subtrees are discarded once.
    def claim(owner, start, stop, lo, hi):
        if isinstance(owner, tuple):
            left, right = owner
        else:
            if owner is not None and end[owner] >= step:
                raise ValueError(f"Live buffers {owner} and {i} overlap")
            if lo == start and hi == stop:
                return i
            left = right = None  # The previous owner has expired.
        mid = (start + stop) // 2
        if lo < mid:
            left = claim(left, start, mid, lo, min(mid, hi))
        if mid < hi:
            right = claim(right, mid, stop, max(mid, lo), hi)
        return i if lo == start and hi == stop else (left, right)

    owners = None
    # Slot zero is before the first step, when all inputs are live.
    delta = [0] * (len(plan) + 3)
    for i, root in enumerate(roots):
        if root == i and sizes[i]:
            step = max(-1, i - n)
            owners = claim(owners, 0, arena, offsets[i], offsets[i] + sizes[i])
            delta[step + 1] += sizes[i]
            delta[end[i] + 2] -= sizes[i]
    return max(accumulate(delta))
