"""Searching algorithms for sorted sequences.

All functions assume the input is sorted in ascending order (the same
precondition as :mod:`bisect` in the standard library) and run in
O(log n) time. Behaviour on unsorted input is undefined.

The boundary functions (``lower_bound`` / ``upper_bound``) are the
building blocks: once you can find where a value's run starts and
ends, counting occurrences or finding an insertion point is trivial.
"""

from __future__ import annotations

from typing import Sequence, TypeVar

T = TypeVar("T")


def binary_search(items: Sequence[T], target: T) -> int:
    """Return an index of ``target`` in sorted ``items``, or -1.

    With duplicates, any matching index may be returned; use
    :func:`lower_bound` if you need the first one.
    """
    lo, hi = 0, len(items) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


def lower_bound(items: Sequence[T], target: T) -> int:
    """First index where ``target`` could be inserted keeping order.

    Equivalently: the index of the first item >= ``target``, or
    ``len(items)`` if every item is smaller. This is the leftmost
    position of ``target`` when it is present.
    """
    lo, hi = 0, len(items)
    while lo < hi:
        mid = (lo + hi) // 2
        if items[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def upper_bound(items: Sequence[T], target: T) -> int:
    """Index just past the last item <= ``target``.

    Equivalently: the index of the first item > ``target``, or
    ``len(items)`` if there is none. Together with
    :func:`lower_bound` it brackets the run of equal items:
    ``items[lower_bound(t):upper_bound(t)]`` is every copy of ``t``.
    """
    lo, hi = 0, len(items)
    while lo < hi:
        mid = (lo + hi) // 2
        if items[mid] <= target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def count_occurrences(items: Sequence[T], target: T) -> int:
    """How many times ``target`` appears in sorted ``items``. O(log n)."""
    return upper_bound(items, target) - lower_bound(items, target)


def insertion_point(items: Sequence[T], target: T) -> int:
    """Where to insert ``target`` so the sequence stays sorted.

    Inserts after any existing copies (matching ``bisect.insort``),
    which keeps insertion stable for equal keys.
    """
    return upper_bound(items, target)
