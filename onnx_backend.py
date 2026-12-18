"""Typed bridge to the bundled head-detector inference runtime."""
from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np


class HeadDetector(Protocol):
    def infer(
        self, bgr: np.ndarray, iou: float = 0.70, min_score: float = 0.05
    ) -> tuple[np.ndarray, float]: ...


BACKEND_PATH = Path(__file__).resolve().parent / "roomsense-aiot" / "detector.py"
_detector_class: Any = None


def _load_detector_class() -> Any:
    if not BACKEND_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy bộ suy luận: {BACKEND_PATH}")
    spec = spec_from_file_location("roomsense_onnx_detector", BACKEND_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Không thể mở bộ suy luận: {BACKEND_PATH}")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    detector_class = getattr(module, "Detector", None)
    if not callable(detector_class):
        raise ImportError("Bộ suy luận không cung cấp detector hợp lệ.")
    return detector_class


def load_detector(model_path: Path) -> HeadDetector:
    global _detector_class
    if _detector_class is None:
        _detector_class = _load_detector_class()
    return cast(HeadDetector, _detector_class(model_path))


def select_heads(boxes: np.ndarray, threshold: float) -> np.ndarray:
    """Mỗi hàng là một khung. Cột thứ năm chứa điểm mà mô hình gán cho đầu người."""
    if not 0.05 <= threshold <= 1:
        raise ValueError("Ngưỡng giữ khung phải từ 0,05 đến 1.")
    return boxes[boxes[:, 4] > threshold]
