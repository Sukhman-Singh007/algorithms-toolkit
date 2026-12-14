import math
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
