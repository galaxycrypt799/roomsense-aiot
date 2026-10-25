import unittest
import numpy as np
from onnx_backend import select_heads


class ThresholdTests(unittest.TestCase):
    def test_strict_threshold(self):
        boxes = np.array([[0, 0, 10, 10, score] for score in (.14, .15, .16)])
        np.testing.assert_array_equal(select_heads(boxes, .15), boxes[2:])
        self.assertEqual(select_heads(boxes[:0], .15).shape, (0, 5))

    def test_outside_detector_range(self):
        for value in (.01, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                select_heads(np.empty((0, 5)), value)
