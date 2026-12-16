"""Weighted graph with traversal, shortest-path, and MST algorithms.

The graph is stored as an adjacency map: ``node -> {neighbour: weight}``.
Nodes can be any hashable type (ints, strings, tuples, ...).

Algorithms:

===================  ============================  ======================
Method               Complexity                    Notes
===================  ============================  ======================
bfs / dfs            O(V + E)                      visit order from a start
dijkstra             O(E log V)                    non-negative weights only
a_star               O(E log V) worst case         heuristic-guided Dijkstra
bellman_ford         O(V * E)                      negative weights OK; raises
                                                   if a negative cycle can
                                                   reach the goal
topological_sort     O(V + E)                      directed graphs; raises on cycle
kruskal_mst          O(E log E)                    undirected; returns a forest
===================  ============================  ======================
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from typing import Callable, Dict, Hashable, List, Tuple

Node = Hashable
Edge = Tuple[Node, Node, float]


class UnionFind:
    """Disjoint-set union with path compression and union by rank.

    Used by Kruskal's algorithm to test in almost-constant amortised
    time whether adding an edge would form a cycle.
    """

    def __init__(self) -> None:
        self._parent: Dict[Node, Node] = {}
        self._rank: Dict[Node, int] = {}

    def add(self, node: Node) -> None:
        if node not in self._parent:
            self._parent[node] = node
            self._rank[node] = 0

    def find(self, node: Node) -> Node:
        """Representative of ``node``'s set, compressing the path."""
        self.add(node)
        root = node
        while self._parent[root] != root:
            root = self._parent[root]
        # Second pass: point every node on the path straight at root.
        while self._parent[node] != root:
            self._parent[node], node = root, self._parent[node]
        return root

    def union(self, a: Node, b: Node) -> bool:
        """Merge the sets containing ``a`` and ``b``.

        Returns True if they were in different sets (a merge happened),
        False if they were already connected.
        """
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return False
        if self._rank[root_a] < self._rank[root_b]:
            root_a, root_b = root_b, root_a
        self._parent[root_b] = root_a
        if self._rank[root_a] == self._rank[root_b]:
            self._rank[root_a] += 1
        return True


class Graph:
    """A weighted graph, directed or undirected.

    >>> g = Graph(directed=False)
    >>> g.add_edge("A", "B", 4)
    >>> g.add_edge("B", "C", 1)
    >>> g.dijkstra("A", "C")
    (5.0, ['A', 'B', 'C'])
    """

    def __init__(self, directed: bool = False) -> None:
        self.directed = directed
        self._adjacency: Dict[Node, Dict[Node, float]] = {}

    # -- construction -------------------------------------------------

    def add_node(self, node: Node) -> None:
        self._adjacency.setdefault(node, {})

    def add_edge(self, source: Node, target: Node, weight: float = 1.0) -> None:
        """Add (or overwrite) an edge. Undirected graphs add both ways."""
        self.add_node(source)
        self.add_node(target)
        self._adjacency[source][target] = weight
        if not self.directed:
            self._adjacency[target][source] = weight

    # -- inspection ---------------------------------------------------

    def nodes(self) -> List[Node]:
        return list(self._adjacency)

    def neighbors(self, node: Node) -> Dict[Node, float]:
        """Mapping of neighbour -> edge weight (a copy)."""
        self._require(node)
        return dict(self._adjacency[node])

    def edges(self) -> List[Edge]:
        """All edges as (source, target, weight).

        Undirected edges are listed once, not once per direction.
        """
        result: List[Edge] = []
        seen = set()
        for source, targets in self._adjacency.items():
            for target, weight in targets.items():
                if not self.directed:
                    key = frozenset((source, target)) if source != target else (source,)
                    if key in seen:
                        continue
                    seen.add(key)
                result.append((source, target, weight))
        return result

    def __contains__(self, node: Node) -> bool:
        return node in self._adjacency

    def __len__(self) -> int:
        return len(self._adjacency)

    def _require(self, node: Node) -> None:
        if node not in self._adjacency:
            raise KeyError(f"node not in graph: {node!r}")

    # -- traversal ------------------------------------------------------

    def bfs(self, start: Node) -> List[Node]:
        """Breadth-first visit order from ``start`` (queue-based).

        Visits nodes level by level, so in an unweighted graph the
        order respects increasing distance from ``start``. Only the
        connected component containing ``start`` is returned.
        """
        self._require(start)
        visited = {start}
        order: List[Node] = []
        queue = deque([start])
        while queue:
            node = queue.popleft()
            order.append(node)
            for neighbour in self._adjacency[node]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append(neighbour)
        return order

    def dfs(self, start: Node) -> List[Node]:
        """Depth-first visit order from ``start`` (explicit stack).

        Iterative rather than recursive so deep graphs cannot hit
        Python's recursion limit. Neighbours are pushed in reverse so
        they are explored in the order their edges were added.
        """
        self._require(start)
        visited = set()
        order: List[Node] = []
        stack = [start]
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            order.append(node)
            for neighbour in reversed(list(self._adjacency[node])):
                if neighbour not in visited:
                    stack.append(neighbour)
        return order

    # -- shortest paths -------------------------------------------------

    def dijkstra(self, start: Node, goal: Node) -> Tuple[float, List[Node]]:
        """Shortest path from ``start`` to ``goal`` as (distance, path).

        Uses a binary heap as the priority queue: O(E log V). All edge
        weights must be non-negative (Dijkstra's greedy step is only
        valid then); a negative weight raises ValueError. Unreachable
        goals return ``(math.inf, [])``.
        """
        self._require(start)
        self._require(goal)
        for source, targets in self._adjacency.items():
            for target, weight in targets.items():
                if weight < 0:
                    raise ValueError(
                        f"negative edge weight {weight} on {source!r} -> {target!r}; "
                        "Dijkstra requires non-negative weights"
                    )

        distances: Dict[Node, float] = {start: 0.0}
        previous: Dict[Node, Node] = {}
        # Heap entries are (distance, tiebreaker, node). The tiebreaker
        # counter means nodes themselves are never compared, so nodes
        # do not need to be orderable.
        counter = 0
        heap: List[Tuple[float, int, Node]] = [(0.0, counter, start)]
        settled = set()

        while heap:
            distance, _, node = heapq.heappop(heap)
            if node in settled:
                continue  # stale heap entry; a shorter path already won
            settled.add(node)
            if node == goal:
                break
            for neighbour, weight in self._adjacency[node].items():
                new_distance = distance + weight
                if new_distance < distances.get(neighbour, math.inf):
                    distances[neighbour] = new_distance
                    previous[neighbour] = node
                    counter += 1
                    heapq.heappush(heap, (new_distance, counter, neighbour))

        if goal not in distances:
            return math.inf, []

        path = [goal]
        while path[-1] != start:
            path.append(previous[path[-1]])
        path.reverse()
        return distances[goal], path

    def a_star(
        self,
        start: Node,
        goal: Node,
        heuristic: Callable[[Node, Node], float],
    ) -> Tuple[float, List[Node]]:
        """Shortest path from ``start`` to ``goal``, guided by a heuristic.

        ``heuristic(node, goal)`` estimates the remaining cost from
        ``node`` to ``goal`` -- for nodes that are grid coordinates,
        Manhattan distance is the classic example. The search orders
        its priority queue by ``g + h`` (cost already paid plus the
        estimate still to come) instead of Dijkstra's ``g`` alone, so
        it explores promising directions first and can stop as soon as
        the goal is popped. With a zero heuristic it *is* Dijkstra.

        The returned path is optimal when the heuristic is
        *admissible* -- it never overestimates the true remaining
        cost. (An overestimating heuristic may return a suboptimal
        path; that trade-off is sometimes made deliberately for speed,
        but it is the caller's choice to make knowingly.) A node is
        re-expanded if a cheaper route to it turns up later, so the
        heuristic does not also need to be consistent. Estimates must
        be finite and non-negative, with ``heuristic(goal, goal)`` of
        0; anything else raises ValueError. Like Dijkstra, negative
        edge weights raise ValueError (use :meth:`bellman_ford`), and
        unreachable goals return ``(math.inf, [])``.
        """
        self._require(start)
        self._require(goal)
        for source, targets in self._adjacency.items():
            for target, weight in targets.items():
                if weight < 0:
                    raise ValueError(
                        f"negative edge weight {weight} on {source!r} -> {target!r}; "
                        "A* requires non-negative weights"
                    )

        # Cache estimates: one call per node keeps a heuristic that
        # changes its mind from corrupting the queue ordering.
        estimates: Dict[Node, float] = {}

        def estimate(node: Node) -> float:
            if node not in estimates:
                value = heuristic(node, goal)
                if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                    raise ValueError(
                        f"heuristic must return a finite, non-negative "
                        f"estimate, got {value!r} for node {node!r}"
                    )
                if node == goal and value != 0:
                    raise ValueError(
                        "heuristic(goal, goal) must be 0, "
                        f"got {value!r}"
                    )
                estimates[node] = float(value)
            return estimates[node]

        estimate(goal)  # validate the goal estimate even if unreachable
        best_g: Dict[Node, float] = {start: 0.0}
        previous: Dict[Node, Node] = {}
        # Heap entries are (g + h, tiebreaker, g, node); the tiebreaker
        # keeps nodes themselves from ever being compared.
        counter = 0
        heap: List[Tuple[float, int, float, Node]] = [
            (estimate(start), counter, 0.0, start)
        ]

        while heap:
            _, _, g_score, node = heapq.heappop(heap)
            if g_score > best_g.get(node, math.inf):
                continue  # stale entry; a cheaper route already won
            if node == goal:
                path = [goal]
                while path[-1] != start:
                    path.append(previous[path[-1]])
                path.reverse()
                return g_score, path
            for neighbour, weight in self._adjacency[node].items():
                new_g = g_score + weight
                if new_g < best_g.get(neighbour, math.inf):
                    best_g[neighbour] = new_g
                    previous[neighbour] = node
                    counter += 1
                    heapq.heappush(
                        heap,
                        (new_g + estimate(neighbour), counter, new_g, neighbour),
                    )

        return math.inf, []

    def bellman_ford(self, start: Node, goal: Node) -> Tuple[float, List[Node]]:
        """Shortest path from ``start`` to ``goal``, negative weights allowed.

        Returns ``(distance, path)`` like :meth:`dijkstra`, and
        ``(math.inf, [])`` for an unreachable goal. Runs in O(V * E):
        a shortest simple path uses at most V - 1 edges, so relaxing
        every edge V - 1 times propagates the true distances one hop
        further on each pass. That is slower than Dijkstra's heap, but
        it stays correct with negative edge weights, where Dijkstra's
        greedy "settle the closest node forever" step breaks.

        If a negative-weight cycle is reachable from ``start`` *and*
        can reach ``goal``, no shortest path exists (looping the cycle
        lowers the cost without bound), so ValueError is raised. A
        negative cycle that cannot reach ``goal`` does not affect the
        answer and is ignored.
        """
        self._require(start)
        self._require(goal)

        distances: Dict[Node, float] = {node: math.inf for node in self._adjacency}
        distances[start] = 0.0
        previous: Dict[Node, Node] = {}

        for _ in range(len(self._adjacency) - 1):
            updated = False
            for source, targets in self._adjacency.items():
                if distances[source] == math.inf:
                    continue
                for target, weight in targets.items():
                    new_distance = distances[source] + weight
                    if new_distance < distances[target]:
                        distances[target] = new_distance
                        previous[target] = source
                        updated = True
            if not updated:
                break  # converged early; no reachable negative cycle

        # One more relaxation pass: any node that can still improve is
        # on, or downstream of, a reachable negative cycle. Propagate
        # that taint along outgoing edges; only if it reaches the goal
        # is the goal's distance actually undefined.
        tainted = set()
        for source, targets in self._adjacency.items():
            if distances[source] == math.inf:
                continue
            for target, weight in targets.items():
                if distances[source] + weight < distances[target]:
                    tainted.add(target)
        stack = list(tainted)
        while stack:
            node = stack.pop()
            for neighbour in self._adjacency[node]:
                if neighbour not in tainted:
                    tainted.add(neighbour)
                    stack.append(neighbour)
        if goal in tainted:
            raise ValueError(
                "negative-weight cycle reachable from "
                f"{start!r} can reach {goal!r}; no shortest path exists"
            )

        if distances[goal] == math.inf:
            return math.inf, []
        if goal == start:
            return 0.0, [start]

        path = [goal]
        seen = {goal}
        while path[-1] != start:
            predecessor = previous[path[-1]]
            if predecessor in seen:  # defensive; see taint check above
                raise ValueError("negative-weight cycle on the shortest path")
            seen.add(predecessor)
            path.append(predecessor)
        path.reverse()
        return distances[goal], path

    # -- ordering / spanning tree ----------------------------------------

    def topological_sort(self) -> List[Node]:
        """Order nodes so every edge points forward (Kahn's algorithm).

        Only meaningful for directed graphs. Raises ValueError if the
        graph contains a cycle, because no such order exists then.
        """
        if not self.directed:
            raise ValueError("topological_sort requires a directed graph")
        in_degree = {node: 0 for node in self._adjacency}
        for targets in self._adjacency.values():
            for target in targets:
                in_degree[target] += 1

        queue = deque(node for node, degree in in_degree.items() if degree == 0)
        order: List[Node] = []
        while queue:
            node = queue.popleft()
            order.append(node)
            for neighbour in self._adjacency[node]:
                in_degree[neighbour] -= 1
                if in_degree[neighbour] == 0:
                    queue.append(neighbour)

        if len(order) != len(self._adjacency):
            raise ValueError("graph contains a cycle; no topological order exists")
        return order

    def kruskal_mst(self) -> Tuple[float, List[Edge]]:
        """Minimum spanning forest via Kruskal's algorithm.

        Returns (total_weight, edges). For a connected graph this is
        the minimum spanning tree; for a disconnected graph it is the
        minimum forest (one tree per component). Undirected only.
        """
        if self.directed:
            raise ValueError("kruskal_mst requires an undirected graph")
        union_find = UnionFind()
        for node in self._adjacency:
            union_find.add(node)

        chosen: List[Edge] = []
        total = 0.0
        for source, target, weight in sorted(self.edges(), key=lambda e: e[2]):
            if union_find.union(source, target):
                chosen.append((source, target, weight))
                total += weight
        return total, chosen
