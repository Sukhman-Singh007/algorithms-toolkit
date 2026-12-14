import bisect
import random
import unittest

from algorithms_toolkit.searching import (
    binary_search,
    count_occurrences,
    insertion_point,
    lower_bound,
    upper_bound,
)


class TestBinarySearch(unittest.TestCase):
    def test_found(self):
        data = [1, 3, 5, 7, 9]
        for i, value in enumerate(data):
            self.assertEqual(binary_search(data, value), i)

    def test_not_found(self):
        data = [1, 3, 5, 7, 9]
        for value in (0, 2, 6, 10):
            self.assertEqual(binary_search(data, value), -1)

    def test_empty_and_single(self):
        self.assertEqual(binary_search([], 1), -1)
        self.assertEqual(binary_search([5], 5), 0)
        self.assertEqual(binary_search([5], 4), -1)

    def test_duplicate_returns_a_matching_index(self):
        data = [1, 2, 2, 2, 3]
        index = binary_search(data, 2)
        self.assertEqual(data[index], 2)


class TestBounds(unittest.TestCase):
    def test_bounds_bracket_duplicates(self):
        data = [1, 2, 2, 2, 3]
        self.assertEqual(lower_bound(data, 2), 1)
        self.assertEqual(upper_bound(data, 2), 4)
        self.assertEqual(count_occurrences(data, 2), 3)

    def test_bounds_for_absent_values(self):
        data = [1, 3, 5]
        self.assertEqual(lower_bound(data, 0), 0)
        self.assertEqual(lower_bound(data, 4), 2)
        self.assertEqual(lower_bound(data, 9), 3)
        self.assertEqual(upper_bound(data, 9), 3)
        self.assertEqual(count_occurrences(data, 4), 0)

    def test_empty(self):
        self.assertEqual(lower_bound([], 1), 0)
        self.assertEqual(upper_bound([], 1), 0)
        self.assertEqual(count_occurrences([], 1), 0)
        self.assertEqual(insertion_point([], 1), 0)

    def test_matches_stdlib_bisect_on_random_data(self):
        rng = random.Random(7)
        data = sorted(rng.randrange(50) for _ in range(300))
        for target in range(-1, 52):
            self.assertEqual(lower_bound(data, target), bisect.bisect_left(data, target))
            self.assertEqual(upper_bound(data, target), bisect.bisect_right(data, target))
            self.assertEqual(insertion_point(data, target), bisect.bisect_right(data, target))
            self.assertEqual(count_occurrences(data, target), data.count(target))


if __name__ == "__main__":
    unittest.main()
