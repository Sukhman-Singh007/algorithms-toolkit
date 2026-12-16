# Algorithms Toolkit

Sorting, searching, and graph algorithms implemented from scratch in
pure Python (standard library only) — with tests, complexity notes, and
a benchmark harness that shows how each sorting algorithm behaves on
different input shapes.

This is a study/portfolio project: the goal is correct, readable,
well-tested implementations I can explain line by line, not raw speed.
Python's built-in `sorted()` (Timsort, written in C) will beat every
implementation here, and the benchmark includes it as a reference row
so that gap is visible rather than hidden.

## What's inside

### Sorting (`algorithms_toolkit/sorting.py`)

| Algorithm | Average | Worst | Extra space* | Stable |
|---|---|---|---|---|
| `insertion_sort` | O(n²) | O(n²) | O(1) | yes |
| `merge_sort` | O(n log n) | O(n log n) | O(n) | yes |
| `quick_sort` | O(n log n) | O(n²) | O(log n) stack | no |
| `heap_sort` | O(n log n) | O(n log n) | O(1) | no |

\* Beyond the copy each function makes so the caller's input is never
mutated — every sort returns a new list.

Design choices worth knowing:

- **Quicksort uses median-of-three pivots** (first/middle/last), which
  avoids the classic O(n²) blow-up on already-sorted input, and an
  **explicit stack** instead of recursion, so unbalanced partitions
  can't hit Python's recursion limit.
- **Merge sort's stability** comes from one character: the merge takes
  from the left half on ties (`<=`), preserving the original order of
  equal items. A test pins this down.
- **Heap sort builds the heap bottom-up** in O(n) instead of inserting
  items one at a time.

### Searching (`algorithms_toolkit/searching.py`)

For sorted sequences, all O(log n): `binary_search`, plus the boundary
functions `lower_bound` / `upper_bound` that bracket the run of equal
items. `count_occurrences` and `insertion_point` are one-liners built
on those bounds, and the tests cross-check every function against the
standard library's `bisect` module on random data.

### Graphs (`algorithms_toolkit/graph.py`)

A weighted `Graph` class (directed or undirected, any hashable node
type) with:

- `bfs` / `dfs` — level-order and depth-first traversal (iterative, so
  deep graphs don't hit the recursion limit)
- `dijkstra(start, goal)` — shortest path as `(distance, path)` using a
  binary heap, O(E log V); negative weights are rejected, unreachable
  goals return `(inf, [])`
- `a_star(start, goal, heuristic)` — Dijkstra guided by an estimate
  of the remaining cost (`heuristic(node, goal)`, e.g. Manhattan
  distance on a grid): the queue is ordered by cost-paid + estimate,
  so promising directions are explored first. Optimal when the
  heuristic never overestimates; a zero heuristic reduces to Dijkstra
- `bellman_ford(start, goal)` — same return shape in O(V · E), but
  negative weights are allowed: it relaxes every edge V − 1 times
  instead of greedily settling nodes, so it stays correct where
  Dijkstra breaks. Raises if a negative-weight cycle can reach the
  goal (looping it would lower the cost without bound, so no shortest
  path exists); a negative cycle that cannot reach the goal is ignored
- `topological_sort()` — Kahn's algorithm; raises on cycles
- `kruskal_mst()` — minimum spanning tree/forest using a union-find
  with path compression and union by rank

### Benchmarks (`algorithms_toolkit/benchmark.py`)

Times each sort (median of several runs) on five input shapes —
random, sorted, reverse-sorted, nearly-sorted, and many-duplicates —
because input shape changes the winner: insertion sort is quadratic on
random data but linear on sorted data, and sorted input is exactly the
case naive quicksort pivots fail on. Every output is verified against
`sorted()` before its time is accepted; a fast wrong answer raises
instead of being reported.

## How to run

Requires Python 3.9+. No dependencies to install.

```bash
# Demo: sorting, searching, Dijkstra, BFS, and an MST on a campus graph
python examples/demo.py

# Benchmarks (options: --size, --repeats, --seed)
python -m algorithms_toolkit.benchmark --size 2000 --repeats 5

# Tests
python -m unittest discover -s tests -v
```

## Example

```python
from algorithms_toolkit import Graph, quick_sort, count_occurrences

ranked = quick_sort([72, 95, 88, 95, 61])     # [61, 72, 88, 95, 95]
count_occurrences(ranked, 95)                 # 2

campus = Graph(directed=False)
campus.add_edge("Library", "Union", 4)
campus.add_edge("Union", "Engineering", 3)
campus.add_edge("Library", "Engineering", 6)
campus.dijkstra("Library", "Engineering")     # (6.0, ['Library', 'Engineering'])
```

## Project layout

```
algorithms_toolkit/
    sorting.py     insertion / merge / quick / heap sort
    searching.py   binary search and bounds
    graph.py       Graph, UnionFind, BFS/DFS/Dijkstra/A*/Bellman-Ford/topo/Kruskal
    benchmark.py   sorting benchmark harness + CLI
examples/demo.py   end-to-end demo
tests/             unittest suite (edge cases + randomised checks)
```

## Honest caveats

- Pure Python: for production code, use `sorted()`, `bisect`, and
  `heapq`. This project exists to understand what those do internally.
- Quicksort's worst case is still O(n²) against adversarial input;
  median-of-three only removes the common sorted-input trap.
- A*'s optimality depends on the caller's heuristic: admissible
  (never overestimating) guarantees the shortest path, while an
  overestimating heuristic can return a suboptimal one. Estimates
  must be finite, non-negative, and 0 at the goal (enforced).
- Dijkstra requires non-negative weights (enforced); use
  `bellman_ford` for negative weights, at O(V · E) instead of
  O(E log V). Note an undirected negative edge is itself a negative
  cycle (traversing it forth and back keeps lowering the cost), so
  `bellman_ford` raises on one.
- Benchmark timings are machine-dependent; compare algorithms within
  one run, not absolute numbers across machines.

## AI assistance

Built with AI assistance (Muse) as part of a weekly portfolio project
series; algorithms, tests, and design notes were reviewed and verified
by running the full test suite and benchmark harness.
