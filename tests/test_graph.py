import math
import random
import unittest

from algorithms_toolkit.graph import Graph, UnionFind


def campus_graph():
    graph = Graph(directed=False)
    graph.add_edge("Library", "Engineering", 6)
    graph.add_edge("Library", "Union", 4)
    graph.add_edge("Union", "Engineering", 3)
    graph.add_edge("Union", "Gym", 8)
    graph.add_edge("Engineering", "Gym", 5)
    graph.add_edge("Gym", "Stadium", 7)
    graph.add_edge("Engineering", "Stadium", 12)
    return graph


class TestGraphBasics(unittest.TestCase):
    def test_undirected_edge_goes_both_ways(self):
        graph = Graph()
        graph.add_edge("A", "B", 2)
        self.assertEqual(graph.neighbors("A"), {"B": 2})
        self.assertEqual(graph.neighbors("B"), {"A": 2})
        self.assertEqual(len(graph.edges()), 1)  # listed once

    def test_directed_edge_is_one_way(self):
        graph = Graph(directed=True)
        graph.add_edge("A", "B", 2)
        self.assertEqual(graph.neighbors("A"), {"B": 2})
        self.assertEqual(graph.neighbors("B"), {})

    def test_unknown_node_raises(self):
        graph = Graph()
        graph.add_node("A")
        with self.assertRaises(KeyError):
            graph.bfs("missing")
        with self.assertRaises(KeyError):
            graph.dijkstra("A", "missing")


class TestTraversal(unittest.TestCase):
    def test_bfs_visits_level_by_level(self):
        graph = Graph()
        graph.add_edge("A", "B")
        graph.add_edge("A", "C")
        graph.add_edge("B", "D")
        self.assertEqual(graph.bfs("A"), ["A", "B", "C", "D"])

    def test_dfs_goes_deep_first(self):
        graph = Graph()
        graph.add_edge("A", "B")
        graph.add_edge("A", "C")
        graph.add_edge("B", "D")
        self.assertEqual(graph.dfs("A"), ["A", "B", "D", "C"])

    def test_traversal_stays_in_component(self):
        graph = Graph()
        graph.add_edge("A", "B")
        graph.add_edge("X", "Y")
        self.assertEqual(sorted(graph.bfs("A")), ["A", "B"])
        self.assertEqual(sorted(graph.dfs("X")), ["X", "Y"])


class TestDijkstra(unittest.TestCase):
    def test_shortest_path_prefers_cheaper_detour(self):
        distance, path = campus_graph().dijkstra("Library", "Stadium")
        # Optimum is 18 (Library-Engineering-Stadium = 6+12, tied with
        # Library-Engineering-Gym-Stadium = 6+5+7); the route through
        # the Union costs 19. Dijkstra keeps the first 18 it finds.
        self.assertEqual(distance, 18)
        self.assertEqual(path, ["Library", "Engineering", "Stadium"])

    def test_start_equals_goal(self):
        distance, path = campus_graph().dijkstra("Library", "Library")
        self.assertEqual(distance, 0)
        self.assertEqual(path, ["Library"])

    def test_unreachable_goal(self):
        graph = campus_graph()
        graph.add_node("Island")
        distance, path = graph.dijkstra("Library", "Island")
        self.assertEqual(distance, math.inf)
        self.assertEqual(path, [])

    def test_negative_weight_rejected(self):
        graph = Graph(directed=True)
        graph.add_edge("A", "B", -1)
        with self.assertRaises(ValueError):
            graph.dijkstra("A", "B")

    def test_unorderable_nodes(self):
        # Nodes that cannot be compared with < must still work: the
        # heap tiebreaker prevents node comparison.
        graph = Graph()
        graph.add_edge(1, "two", 1)
        graph.add_edge("two", (3,), 1)
        distance, path = graph.dijkstra(1, (3,))
        self.assertEqual(distance, 2)
        self.assertEqual(path, [1, "two", (3,)])


class TestAStar(unittest.TestCase):
    def test_grid_with_manhattan_heuristic(self):
        # 4x4 grid, unit steps, one wall cell removed at (1, 1); the
        # shortest (0, 0) -> (3, 3) route is still 6 steps around it.
        graph = Graph(directed=False)
        for x in range(4):
            for y in range(4):
                if (x, y) == (1, 1):
                    continue
                for dx, dy in ((1, 0), (0, 1)):
                    neighbour = (x + dx, y + dy)
                    if neighbour[0] < 4 and neighbour[1] < 4 and neighbour != (1, 1):
                        graph.add_edge((x, y), neighbour, 1)
        manhattan = lambda node, goal: abs(node[0] - goal[0]) + abs(node[1] - goal[1])
        distance, path = graph.a_star((0, 0), (3, 3), manhattan)
        self.assertEqual(distance, 6)
        self.assertEqual((path[0], path[-1]), ((0, 0), (3, 3)))
        self.assertNotIn((1, 1), path)
        walked = sum(graph.neighbors(a)[b] for a, b in zip(path, path[1:]))
        self.assertEqual(walked, distance)

    def test_zero_heuristic_agrees_with_dijkstra(self):
        rng = random.Random(20261216)
        for _ in range(50):
            graph = Graph(directed=True)
            for node in range(8):
                graph.add_node(node)
            for _ in range(20):
                graph.add_edge(rng.randrange(8), rng.randrange(8), rng.randint(0, 9))
            expected_distance, _ = graph.dijkstra(0, 7)
            distance, path = graph.a_star(0, 7, lambda node, goal: 0)
            self.assertEqual(distance, expected_distance)
            if path:
                walked = sum(
                    graph.neighbors(a)[b] for a, b in zip(path, path[1:])
                )
                self.assertEqual(walked, distance)

    def test_start_equals_goal_and_unreachable(self):
        graph = campus_graph()
        graph.add_node("Island")
        zero = lambda node, goal: 0
        self.assertEqual(
            graph.a_star("Library", "Library", zero), (0.0, ["Library"])
        )
        self.assertEqual(
            graph.a_star("Library", "Island", zero), (math.inf, [])
        )

    def test_negative_weight_rejected(self):
        graph = Graph(directed=True)
        graph.add_edge("A", "B", -1)
        with self.assertRaises(ValueError):
            graph.a_star("A", "B", lambda node, goal: 0)

    def test_invalid_heuristic_rejected(self):
        graph = campus_graph()
        for bad in (-1, math.inf, math.nan, True):
            with self.assertRaises(ValueError):
                graph.a_star(
                    "Library", "Stadium",
                    lambda node, goal, bad=bad: 0 if node == goal else bad,
                )
        # The goal's own estimate must be exactly 0.
        with self.assertRaises(ValueError):
            graph.a_star("Library", "Stadium", lambda node, goal: 1)

    def test_unknown_node_raises(self):
        graph = Graph()
        graph.add_node("A")
        with self.assertRaises(KeyError):
            graph.a_star("A", "missing", lambda node, goal: 0)


class TestTopologicalSort(unittest.TestCase):
    def test_order_respects_every_edge(self):
        graph = Graph(directed=True)
        graph.add_edge("CSCE 1030", "CSCE 1040")
        graph.add_edge("CSCE 1040", "CSCE 3110")
        graph.add_edge("MATH 1710", "CSCE 3110")
        graph.add_edge("CSCE 3110", "CSCE 4110")
        order = graph.topological_sort()
        position = {node: i for i, node in enumerate(order)}
        for source, target, _ in graph.edges():
            self.assertLess(position[source], position[target])
        self.assertEqual(len(order), 5)

    def test_cycle_raises(self):
        graph = Graph(directed=True)
        graph.add_edge("A", "B")
        graph.add_edge("B", "A")
        with self.assertRaises(ValueError):
            graph.topological_sort()

    def test_undirected_raises(self):
        with self.assertRaises(ValueError):
            campus_graph().topological_sort()


class TestKruskal(unittest.TestCase):
    def test_mst_total_and_edge_count(self):
        total, edges = campus_graph().kruskal_mst()
        # Cheapest connecting set: Union-Engineering 3, Library-Union 4,
        # Engineering-Gym 5, Gym-Stadium 7 -> 19 over 4 edges (5 nodes).
        self.assertEqual(total, 19)
        self.assertEqual(len(edges), 4)

    def test_disconnected_graph_returns_forest(self):
        graph = Graph()
        graph.add_edge("A", "B", 1)
        graph.add_edge("X", "Y", 2)
        total, edges = graph.kruskal_mst()
        self.assertEqual(total, 3)
        self.assertEqual(len(edges), 2)

    def test_directed_raises(self):
        graph = Graph(directed=True)
        graph.add_edge("A", "B", 1)
        with self.assertRaises(ValueError):
            graph.kruskal_mst()


class TestBellmanFord(unittest.TestCase):
    def test_negative_edge_beats_direct_route(self):
        # Dijkstra refuses this graph outright; Bellman-Ford finds
        # A -> B -> C = 5 + (-4) = 1, cheaper than the direct A -> C = 2.
        graph = Graph(directed=True)
        graph.add_edge("A", "C", 2)
        graph.add_edge("A", "B", 5)
        graph.add_edge("B", "C", -4)
        with self.assertRaises(ValueError):
            graph.dijkstra("A", "C")
        self.assertEqual(graph.bellman_ford("A", "C"), (1.0, ["A", "B", "C"]))

    def test_agrees_with_dijkstra_on_non_negative_graphs(self):
        rng = random.Random(20261215)
        for _ in range(50):
            graph = Graph(directed=True)
            for node in range(8):
                graph.add_node(node)
            for _ in range(20):
                graph.add_edge(rng.randrange(8), rng.randrange(8), rng.randint(0, 9))
            expected_distance, _ = graph.dijkstra(0, 7)
            distance, path = graph.bellman_ford(0, 7)
            self.assertEqual(distance, expected_distance)
            if path:
                # The returned path must actually realise the distance.
                walked = sum(
                    graph.neighbors(a)[b] for a, b in zip(path, path[1:])
                )
                self.assertEqual(walked, distance)
                self.assertEqual((path[0], path[-1]), (0, 7))

    def test_unreachable_goal(self):
        graph = Graph(directed=True)
        graph.add_edge("A", "B", -1)
        graph.add_node("Z")
        self.assertEqual(graph.bellman_ford("A", "Z"), (math.inf, []))

    def test_start_is_goal(self):
        graph = Graph(directed=True)
        graph.add_edge("A", "B", -1)
        self.assertEqual(graph.bellman_ford("A", "A"), (0.0, ["A"]))

    def test_negative_cycle_reaching_goal_raises(self):
        graph = Graph(directed=True)
        graph.add_edge("A", "B", 1)
        graph.add_edge("B", "C", -2)
        graph.add_edge("C", "B", 1)  # B -> C -> B totals -1 per loop
        graph.add_edge("C", "D", 1)
        with self.assertRaises(ValueError):
            graph.bellman_ford("A", "D")

    def test_negative_cycle_not_reaching_goal_is_ignored(self):
        graph = Graph(directed=True)
        graph.add_edge("A", "B", 1)
        graph.add_edge("B", "C", -2)
        graph.add_edge("C", "B", 1)  # negative cycle, but a dead end
        graph.add_edge("A", "D", 3)
        self.assertEqual(graph.bellman_ford("A", "D"), (3.0, ["A", "D"]))

    def test_undirected_negative_edge_is_a_negative_cycle(self):
        # Both directions exist, so A -> B -> A totals -2 per loop.
        graph = Graph(directed=False)
        graph.add_edge("A", "B", -1)
        with self.assertRaises(ValueError):
            graph.bellman_ford("A", "B")

    def test_unknown_node_raises(self):
        graph = Graph(directed=True)
        graph.add_node("A")
        with self.assertRaises(KeyError):
            graph.bellman_ford("A", "missing")


class TestUnionFind(unittest.TestCase):
    def test_union_and_find(self):
        uf = UnionFind()
        self.assertTrue(uf.union("A", "B"))
        self.assertTrue(uf.union("B", "C"))
        self.assertFalse(uf.union("A", "C"))  # already connected
        self.assertEqual(uf.find("A"), uf.find("C"))
        self.assertNotEqual(uf.find("A"), uf.find("Z"))


if __name__ == "__main__":
    unittest.main()
