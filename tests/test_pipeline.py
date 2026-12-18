import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from benchmark import summarize, OUT, GRID
from detection_metrics import match_grid
from model_store import settings
from occupancy import OccupancyThresholds
from video import analyze_video


class PipelineTests(unittest.TestCase):
    def test_unique_match(self):
        gt = np.array([[0, 0, 8, 8], [20, 20, 25, 25]], float)
        pred = np.array([[0, 0, 8, 8, .9], [0, 0, 8, 8, .7]], float)
        self.assertEqual(match_grid(pred, gt)[:, 0].tolist(), [True, False])

    def test_calibration_and_heldout_scores(self):
        import json
        for key in ["finetuned", "baseline_frozen"]:
            path = OUT / f"{key}.json"
            result = json.loads(path.read_text())
            self.assertEqual(result["sha256"], settings(key)["sha256"])
            grid = pd.read_csv(OUT / f"{key}_grid.csv")
            self.assertEqual(grid.threshold.tolist(), GRID)
            self.assertEqual(grid.loc[grid.mae.idxmin(), "threshold"], settings(key)["threshold"])
            val = pd.read_csv(OUT / f"{key}_val.csv")
            self.assertEqual(val.image.nunique(), 400)
            self.assertEqual(len(val), 400 * len(GRID))
            for split, n in [("test_a", 500), ("test_b", 493)]:
                df = pd.read_csv(OUT / f"{key}_{split}.csv")
                self.assertEqual(df.image.nunique(), n)
                self.assertTrue(set(df.image).isdisjoint(val.image))
                for name, value in summarize(df).items():
                    self.assertAlmostEqual(result[split][name], value)

    def test_video_sampling(self):
        class Fixed:
            def infer(self, frame, iou):
                return np.array([[1, 2, 9, 11, .9]], dtype=float), 3.0
        with tempfile.NamedTemporaryFile(suffix=".avi", delete=False) as temp:
            path = Path(temp.name)
        try:
            video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15, (64, 48))
            self.assertTrue(video.isOpened())
            for _ in range(31):
                video.write(np.zeros((48, 64, 3), np.uint8))
            video.release()
            result, frame = analyze_video(path.read_bytes(), "test.avi", Fixed(), .15, .7, 40, OccupancyThresholds())
            self.assertEqual(result.khung_hinh.tolist(), [0, 15, 30])
            self.assertEqual(result.thoi_diem_giay.tolist(), [0., 1., 2.])
            self.assertEqual(result.so_nguoi_uoc_luong.tolist(), [1, 1, 1])
            self.assertEqual(frame.shape, (48, 64, 3))
        finally:
            path.unlink(missing_ok=True)
