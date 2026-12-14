"""Algorithms toolkit: sorting, searching, and graph algorithms.

Implemented from scratch in pure Python (standard library only) as a
study/portfolio project: every algorithm documents its complexity,
edge cases are covered by tests, and a benchmark harness shows how
the sorting algorithms behave on different input shapes.
"""

from .graph import Graph, UnionFind
from .searching import (
    binary_search,
    count_occurrences,
    insertion_point,
    lower_bound,
    upper_bound,
)
from .sorting import heap_sort, insertion_sort, merge_sort, quick_sort

__all__ = [
    "Graph",
    "UnionFind",
    "binary_search",
    "count_occurrences",
    "heap_sort",
    "insertion_point",
    "insertion_sort",
    "lower_bound",
    "merge_sort",
    "quick_sort",
    "upper_bound",
]

__version__ = "1.0.0"
