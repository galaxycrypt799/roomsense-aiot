import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "roomsense-aiot"
spec = importlib.util.spec_from_file_location("room_detector", ROOT / "detector.py")
detector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(detector)


class DetectorTests(unittest.TestCase):
    def test_model_files_match_settings(self):
        folder = ROOT / "models"
        config = json.loads((folder / "settings.json").read_text(encoding="utf8"))
        for key in ("baseline_frozen", "finetuned"):
            path = folder / (key + ".onnx")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), config[key]["sha256"])
            self.assertEqual(detector.Detector(path).size, config[key]["size"])

    def test_duplicate_boxes_and_padding(self):
        # Ảnh 80 × 40 được đệm 20 điểm ở trên và dưới. Hai khung cùng tâm chỉ giữ một.
        img = np.zeros((40, 80, 3), dtype=np.uint8)
        _, ratio, left, top = detector.letterbox(img, 80)
        raw = np.array([[[40, 40, 10, 20, .91], [40, 40, 10, 20, .87]]], dtype=np.float32)
        boxes = detector.decode(raw.transpose(0, 2, 1), img.shape, ratio, left, top, .7)
        np.testing.assert_allclose(boxes, [[35, 10, 45, 30, .91]])
