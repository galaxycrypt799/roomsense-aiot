import unittest

from occupancy import (
    ACTIVE,
    CROWDED,
    EMPTY,
    LOW,
    OccupancyThresholds,
    classify_room_state,
    representative_count,
)


class OccupancyStateTests(unittest.TestCase):
    def test_classifies_room_using_capacity_boundaries(self):
        self.assertEqual(classify_room_state(0, 40), EMPTY)
        self.assertEqual(classify_room_state(1, 40), LOW)
        self.assertEqual(classify_room_state(10, 40), LOW)
        self.assertEqual(classify_room_state(11, 40), ACTIVE)
        self.assertEqual(classify_room_state(29, 40), ACTIVE)
        self.assertEqual(classify_room_state(30, 40), CROWDED)
        self.assertEqual(classify_room_state(45, 40), CROWDED)

    def test_rejects_invalid_counts_capacity_and_thresholds(self):
        with self.assertRaises(ValueError):
            classify_room_state(-1, 40)
        with self.assertRaises(ValueError):
            classify_room_state(1, 0)
        with self.assertRaises(TypeError):
            classify_room_state(True, 40)
        with self.assertRaises(ValueError):
            OccupancyThresholds(0.8, 0.5)

    def test_median_count_reduces_single_frame_spikes(self):
        self.assertEqual(representative_count([10, 11, 40, 12, 9]), 11)
        self.assertEqual(representative_count([3, 4]), 4)

    def test_rejects_empty_or_invalid_count_series(self):
        with self.assertRaises(ValueError):
            representative_count([])
        with self.assertRaises(ValueError):
            representative_count([1, -1])

    def test_same_count_different_capacity(self):
        self.assertEqual(classify_room_state(30, 40), CROWDED)
        self.assertEqual(classify_room_state(30, 60), ACTIVE)

    def test_custom_thresholds(self):
        thresholds = OccupancyThresholds(0.2, 0.8)
        self.assertEqual(classify_room_state(30, 40, thresholds), ACTIVE)
        self.assertEqual(classify_room_state(32, 40, thresholds), CROWDED)


if __name__ == "__main__":
    unittest.main()
