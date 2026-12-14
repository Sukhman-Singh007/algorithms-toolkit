import unittest

from algorithms_toolkit.benchmark import SCENARIOS, run_benchmarks, time_algorithm
from algorithms_toolkit.sorting import merge_sort


class TestBenchmark(unittest.TestCase):
    def test_scenarios_produce_requested_size(self):
        import random

        for name, make_data in SCENARIOS.items():
            with self.subTest(scenario=name):
                self.assertEqual(len(make_data(100, random.Random(1))), 100)

    def test_time_algorithm_verifies_output(self):
        def wrong(data):
            return data  # not sorted

        with self.assertRaises(AssertionError):
            time_algorithm(wrong, [3, 1, 2], repeats=1)

    def test_time_algorithm_returns_non_negative(self):
        self.assertGreaterEqual(time_algorithm(merge_sort, [3, 1, 2], repeats=2), 0)

    def test_run_benchmarks_table(self):
        table = run_benchmarks(size=50, repeats=1, seed=1)
        self.assertIn("merge_sort", table)
        self.assertIn("random", table)
        self.assertIn("verified", table)


if __name__ == "__main__":
    unittest.main()
