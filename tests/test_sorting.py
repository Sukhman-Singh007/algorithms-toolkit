import random
import unittest

from algorithms_toolkit.sorting import SORTING_ALGORITHMS


class SortingTestCase(unittest.TestCase):
    """Every algorithm must satisfy the same contract."""

    def check_all(self, data):
        expected = sorted(data)
        for name, func in SORTING_ALGORITHMS.items():
            with self.subTest(algorithm=name, data=data[:20]):
                original = list(data)
                self.assertEqual(func(data), expected)
                self.assertEqual(data, original, "input must not be mutated")


class TestSortingEdgeCases(SortingTestCase):
    def test_empty(self):
        self.check_all([])

    def test_single_element(self):
        self.check_all([42])

    def test_two_elements_both_orders(self):
        self.check_all([1, 2])
        self.check_all([2, 1])

    def test_all_equal(self):
        self.check_all([7] * 50)

    def test_already_sorted(self):
        self.check_all(list(range(200)))

    def test_reverse_sorted(self):
        self.check_all(list(range(200, 0, -1)))

    def test_negatives_and_duplicates(self):
        self.check_all([3, -1, 3, 0, -5, 2, -1, 3])

    def test_strings(self):
        self.check_all(["pear", "apple", "kiwi", "apple", "banana"])

    def test_accepts_any_iterable(self):
        for func in SORTING_ALGORITHMS.values():
            self.assertEqual(func((3, 1, 2)), [1, 2, 3])
            self.assertEqual(func(x for x in [3, 1, 2]), [1, 2, 3])


class TestSortingRandomised(SortingTestCase):
    def test_random_inputs_match_builtin(self):
        rng = random.Random(1234)
        for size in (10, 100, 1000):
            data = [rng.randrange(-500, 500) for _ in range(size)]
            self.check_all(data)

    def test_many_duplicates(self):
        rng = random.Random(99)
        self.check_all([rng.randrange(5) for _ in range(500)])


class TestStability(unittest.TestCase):
    """merge_sort and insertion_sort are documented as stable."""

    def test_stable_sorts_preserve_equal_order(self):
        # (key, original_position): sorting tuples compares position
        # on ties, which would mask instability, so sort by key via a
        # wrapper class that only compares keys.
        class Item:
            def __init__(self, key, position):
                self.key = key
                self.position = position

            def __lt__(self, other):
                return self.key < other.key

            def __le__(self, other):
                return self.key <= other.key

            def __gt__(self, other):
                return self.key > other.key

        items = [Item(key, i) for i, key in enumerate([2, 1, 2, 1, 2, 1])]
        for name in ("merge_sort", "insertion_sort"):
            with self.subTest(algorithm=name):
                result = SORTING_ALGORITHMS[name](items)
                self.assertEqual([item.key for item in result], [1, 1, 1, 2, 2, 2])
                self.assertEqual(
                    [item.position for item in result], [1, 3, 5, 0, 2, 4]
                )


if __name__ == "__main__":
    unittest.main()
