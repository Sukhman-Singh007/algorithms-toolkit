"""Benchmark harness: how the sorting algorithms behave in practice.

Each algorithm gets *identical* input for a given scenario (the sort
functions never mutate their input, and the harness passes a fresh
list copy anyway), its output is verified against ``sorted()``, and
the reported time is the median of several runs to dampen noise.

Scenarios matter as much as size: insertion sort is quadratic on
random data but linear on sorted data, and median-of-three quicksort
exists precisely because sorted input is the naive pivot's worst case.

Run it with::

    python -m algorithms_toolkit.benchmark [--size N] [--repeats R]

Timings are machine-dependent; compare algorithms within one run,
not absolute numbers across machines. Pure-Python implementations
will not beat the built-in Timsort (``sorted``), which is included as
a reference row.
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from typing import Callable, Dict, List

from .sorting import SORTING_ALGORITHMS

Scenario = Callable[[int, random.Random], List[int]]


def _random_data(size: int, rng: random.Random) -> List[int]:
    return [rng.randrange(size * 10) for _ in range(size)]


def _sorted_data(size: int, rng: random.Random) -> List[int]:
    return list(range(size))


def _reverse_sorted_data(size: int, rng: random.Random) -> List[int]:
    return list(range(size, 0, -1))


def _nearly_sorted_data(size: int, rng: random.Random) -> List[int]:
    data = list(range(size))
    # Displace ~1% of elements with random swaps.
    for _ in range(max(1, size // 100)):
        i, j = rng.randrange(size), rng.randrange(size)
        data[i], data[j] = data[j], data[i]
    return data


def _many_duplicates_data(size: int, rng: random.Random) -> List[int]:
    return [rng.randrange(10) for _ in range(size)]


SCENARIOS: Dict[str, Scenario] = {
    "random": _random_data,
    "sorted": _sorted_data,
    "reverse-sorted": _reverse_sorted_data,
    "nearly-sorted": _nearly_sorted_data,
    "many-duplicates": _many_duplicates_data,
}


def time_algorithm(
    func: Callable[[List[int]], List[int]],
    data: List[int],
    repeats: int,
) -> float:
    """Median wall-clock seconds for ``func`` on copies of ``data``.

    Raises AssertionError if the output is not the correctly sorted
    data — a fast wrong answer is not a benchmark result.
    """
    expected = sorted(data)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = func(list(data))
        times.append(time.perf_counter() - start)
        if result != expected:
            raise AssertionError(f"{func.__name__} returned incorrectly sorted data")
    return statistics.median(times)


def run_benchmarks(size: int = 2000, repeats: int = 5, seed: int = 42) -> str:
    """Run every scenario and return a formatted results table."""
    algorithms = dict(SORTING_ALGORITHMS)
    algorithms["built-in sorted()"] = sorted

    lines = [
        f"Sorting benchmarks (n={size}, median of {repeats} runs, seed={seed})",
        "",
    ]
    header = f"{'scenario':<18}" + "".join(f"{name:>20}" for name in algorithms)
    lines.append(header)
    lines.append("-" * len(header))

    for scenario_name, make_data in SCENARIOS.items():
        data = make_data(size, random.Random(seed))
        row = f"{scenario_name:<18}"
        for func in algorithms.values():
            seconds = time_algorithm(func, data, repeats)
            row += f"{seconds * 1000:>17.2f} ms"
        lines.append(row)

    lines.append("")
    lines.append("All outputs verified against sorted(). Times are machine-dependent.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=2000, help="items per scenario")
    parser.add_argument("--repeats", type=int, default=5, help="runs per measurement")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()
    if args.size <= 0 or args.repeats <= 0:
        parser.error("--size and --repeats must be positive")
    print(run_benchmarks(size=args.size, repeats=args.repeats, seed=args.seed))


if __name__ == "__main__":
    main()
