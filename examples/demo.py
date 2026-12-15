"""Small end-to-end demo of the toolkit. Run from the repo root:

    python examples/demo.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from algorithms_toolkit import Graph, binary_search, count_occurrences, quick_sort


def main() -> None:
    scores = [72, 95, 88, 95, 61, 88, 100, 74]
    ranked = quick_sort(scores)
    print("scores:        ", scores)
    print("sorted:        ", ranked)
    print("index of 88:   ", binary_search(ranked, 88))
    print("count of 95:   ", count_occurrences(ranked, 95))

    # Campus walking routes (minutes between buildings).
    campus = Graph(directed=False)
    campus.add_edge("Library", "Engineering", 6)
    campus.add_edge("Library", "Union", 4)
    campus.add_edge("Union", "Engineering", 3)
    campus.add_edge("Union", "Gym", 8)
    campus.add_edge("Engineering", "Gym", 5)
    campus.add_edge("Gym", "Stadium", 7)
    campus.add_edge("Engineering", "Stadium", 12)

    distance, path = campus.dijkstra("Library", "Stadium")
    print(f"\nLibrary -> Stadium: {distance:.0f} min via {' -> '.join(path)}")
    print("BFS from Library:  ", campus.bfs("Library"))

    # Negative weights (e.g. a rebate on one leg) need Bellman-Ford:
    # Dijkstra's greedy settle step is invalid once an edge can refund.
    fares = Graph(directed=True)
    fares.add_edge("Home", "Airport", 30)
    fares.add_edge("Home", "Downtown", 12)
    fares.add_edge("Downtown", "Airport", 40)
    fares.add_edge("Airport", "Downtown", -25)  # shuttle credit
    distance, path = fares.bellman_ford("Home", "Downtown")
    print(f"\nHome -> Downtown: ${distance:.0f} via {' -> '.join(path)}")

    total, mst = campus.kruskal_mst()
    print(f"\nCheapest network connecting all buildings: {total:.0f} min of paths")
    for source, target, weight in mst:
        print(f"  {source} -- {target} ({weight:.0f})")


if __name__ == "__main__":
    main()
