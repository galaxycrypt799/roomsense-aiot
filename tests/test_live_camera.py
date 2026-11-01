import unittest

import av
import numpy as np

from live_camera import make_live_video_callback
from occupancy import OccupancyThresholds


class StubDetector:
    def __init__(self):
        self.calls = 0

    def infer(self, frame, iou=0.70, min_score=0.05):
        self.calls += 1
        boxes = np.asarray([
            [20, 50, 70, 100, 0.9],
            [100, 50, 150, 100, 0.1],
        ], dtype=np.float32)
        return boxes, 12.0


class LiveCameraTests(unittest.TestCase):
    def test_processes_each_frame_and_filters_low_confidence_boxes(self):
        detector = StubDetector()
        callback = make_live_video_callback(
            detector,
            confidence=0.15,
            nms_iou=0.7,
            capacity=40,
            thresholds=OccupancyThresholds(),
        )
        source = np.zeros((240, 320, 3), dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(source, format="bgr24")

        output = callback(frame).to_ndarray(format="bgr24")

        self.assertEqual(detector.calls, 1)
        self.assertEqual(output.shape, source.shape)
        high_confidence_box = output[49:102, 19:72]
        yellow_pixels = (
            (high_confidence_box[:, :, 0] < 100)
            & (high_confidence_box[:, :, 1] > 170)
            & (high_confidence_box[:, :, 2] > 200)
        )
        self.assertTrue(np.any(yellow_pixels))
        low_confidence_box = output[49:102, 99:152]
        self.assertFalse(
            np.any(
                (low_confidence_box[:, :, 0] < 100)
                & (low_confidence_box[:, :, 1] > 170)
                & (low_confidence_box[:, :, 2] > 200)
            )
        )


if __name__ == "__main__":
    unittest.main()
