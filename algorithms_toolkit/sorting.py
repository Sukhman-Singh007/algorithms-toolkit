"""Sorting algorithms implemented from scratch.

Every public function returns a *new* list and never mutates its input,
so callers can safely reuse the original data (the benchmark harness
relies on this to give each algorithm identical input).

Complexities (n = number of items):

==================  ============  ============  ========  ======
Algorithm           Average       Worst         Extra     Stable
==================  ============  ============  ========  ======
insertion_sort      O(n^2)        O(n^2)        O(1)*     yes
merge_sort          O(n log n)    O(n log n)    O(n)      yes
quick_sort          O(n log n)    O(n^2)        O(log n)  no
heap_sort           O(n log n)    O(n log n)    O(1)*     no
==================  ============  ============  ========  ======

* plus the O(n) copy this module makes so the input is left untouched.

Items only need to support ``<`` comparisons with each other.
"""

from __future__ import annotations

from typing import Iterable, List, TypeVar

T = TypeVar("T")


def insertion_sort(items: Iterable[T]) -> List[T]:
    """Sort by growing a sorted prefix one item at a time.

    Best on small or nearly-sorted inputs: an already-sorted list costs
    O(n) because the inner loop never shifts anything. Stable, because
    an item is only shifted past strictly greater items.
    """
    result = list(items)
    for i in range(1, len(result)):
        current = result[i]
        j = i - 1
        while j >= 0 and result[j] > current:
            result[j + 1] = result[j]
            j -= 1
        result[j + 1] = current
    return result


def merge_sort(items: Iterable[T]) -> List[T]:
    """Sort by divide and conquer: split, sort halves, merge them.

    Guaranteed O(n log n) and stable (ties take from the left half
    first, preserving the original order of equal items), at the cost
    of O(n) extra space for the merge buffers.
    """
    data = list(items)
    if len(data) <= 1:
        return data
    mid = len(data) // 2
    left = merge_sort(data[:mid])
    right = merge_sort(data[mid:])
    return _merge(left, right)


def _merge(left: List[T], right: List[T]) -> List[T]:
    merged: List[T] = []
    i = j = 0
    while i < len(left) and j < len(right):
        # "<=" (not "<") is what makes the sort stable: on a tie the
        # left-half item, which appeared first originally, wins.
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def quick_sort(items: Iterable[T]) -> List[T]:
    """Sort by partitioning around a pivot, then sorting each side.

    Uses median-of-three pivot selection (first/middle/last), which
    avoids the classic O(n^2) blow-up on already-sorted input that a
    naive first/last-element pivot suffers. The partition loop is
    iterative with an explicit stack, so deeply unbalanced partitions
    cannot hit Python's recursion limit; the smaller side is pushed
    last so the stack stays O(log n) in the average case.

    Worst case is still O(n^2) (an adversary can force bad pivots);
    merge_sort / heap_sort are the guaranteed O(n log n) options.
    """
    data = list(items)
    if len(data) <= 1:
        return data
    stack = [(0, len(data) - 1)]
    while stack:
        lo, hi = stack.pop()
        if lo >= hi:
            continue
        pivot_index = _partition(data, lo, hi)
        # Push the larger side first so the smaller side is processed
        # next; this bounds the explicit stack depth.
        left = (lo, pivot_index - 1)
        right = (pivot_index + 1, hi)
        if left[1] - left[0] > right[1] - right[0]:
            stack.append(left)
            stack.append(right)
        else:
            stack.append(right)
            stack.append(left)
    return data


def _partition(data: List[T], lo: int, hi: int) -> int:
    """Lomuto partition around a median-of-three pivot.

    Returns the pivot's final index; everything left of it is <= the
    pivot and everything right of it is > the pivot.
    """
    mid = (lo + hi) // 2
    # Order data[lo] <= data[mid] <= data[hi], then use data[mid].
    if data[mid] < data[lo]:
        data[lo], data[mid] = data[mid], data[lo]
    if data[hi] < data[lo]:
        data[lo], data[hi] = data[hi], data[lo]
    if data[hi] < data[mid]:
        data[mid], data[hi] = data[hi], data[mid]
    # Park the pivot at hi, where Lomuto partitioning expects it.
    data[mid], data[hi] = data[hi], data[mid]
    pivot = data[hi]

    store = lo
    for i in range(lo, hi):
        if data[i] <= pivot:
            data[store], data[i] = data[i], data[store]
            store += 1
    data[store], data[hi] = data[hi], data[store]
    return store


def heap_sort(items: Iterable[T]) -> List[T]:
    """Sort by building a max-heap, then repeatedly extracting the max.

    Guaranteed O(n log n) with O(1) extra space (beyond the input
    copy). Not stable: equal items may be reordered by the heap swaps.
    The heap is built bottom-up in O(n) rather than by n insertions.
    """
    data = list(items)
    n = len(data)
    # Build the max-heap: parents occupy indices [0, n // 2).
    for start in range(n // 2 - 1, -1, -1):
        _sift_down(data, start, n)
    # Move the maximum (index 0) to the end of the shrinking heap.
    for end in range(n - 1, 0, -1):
        data[0], data[end] = data[end], data[0]
        _sift_down(data, 0, end)
    return data


def _sift_down(data: List[T], root: int, size: int) -> None:
    """Restore the max-heap property below ``root`` within ``size``."""
    while True:
        largest = root
        left = 2 * root + 1
        right = left + 1
        if left < size and data[left] > data[largest]:
            largest = left
        if right < size and data[right] > data[largest]:
            largest = right
        if largest == root:
            return
        data[root], data[largest] = data[largest], data[root]
        root = largest


#: All sorting algorithms, keyed by display name (used by benchmarks).
SORTING_ALGORITHMS = {
    "insertion_sort": insertion_sort,
    "merge_sort": merge_sort,
    "quick_sort": quick_sort,
    "heap_sort": heap_sort,
}
