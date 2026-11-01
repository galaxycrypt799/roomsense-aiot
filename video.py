"""Mỗi 15 khung lấy một mẫu. Tệp tạm chỉ tồn tại trong lượt xử lý."""
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from live_camera import detect_frame
from onnx_backend import HeadDetector
from occupancy import OccupancyThresholds, classify_room_state

MAX_VIDEO_BYTES = 200 * 1024 * 1024
VIDEO_FRAME_STRIDE = 15
VIDEO_MAX_FRAMES = 120


def analyze_video(
    video_bytes: bytes,
    filename: str,
    model: HeadDetector,
    confidence: float,
    nms_iou: float,
    capacity: int,
    thresholds: OccupancyThresholds,
) -> tuple[pd.DataFrame, np.ndarray]:
    suffix = Path(filename).suffix.lower() or ".mp4"
    if len(video_bytes) > MAX_VIDEO_BYTES:
        raise ValueError("Video vượt quá 200 MB.")
    records: list[dict[str, int | float | str]] = []
    last_image: np.ndarray | None = None

    if suffix not in {".mp4", ".mov", ".avi", ".mkv"}:
        raise ValueError("Định dạng video không hỗ trợ.")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
        video_path = Path(temp.name)
    try:
        video_path.write_bytes(video_bytes)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise ValueError("Không đọc được video. Hãy thử tệp MP4/MOV hợp lệ.")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            capture.release()
            raise ValueError("Video không cung cấp tốc độ khung hình hợp lệ.")
        frame_index = -1
        sampled = 0
        try:
            while sampled < VIDEO_MAX_FRAMES:
                ok, frame_bgr = capture.read()
                if not ok:
                    break
                frame_index += 1
                if frame_index % VIDEO_FRAME_STRIDE:
                    continue

                count, mean_confidence, inference_ms, last_image = detect_frame(
                    model, frame_bgr, confidence, nms_iou
                )
                records.append({
                    "khung_hinh": frame_index,
                    "thoi_diem_giay": round(frame_index / fps, 2),
                    "so_nguoi_uoc_luong": count,
                    "trang_thai_phong": classify_room_state(
                        count, capacity, thresholds
                    ),
                    "do_tin_cay_trung_binh": round(mean_confidence, 4),
                    "thoi_gian_xu_ly_ms": round(inference_ms, 2),
                })
                sampled += 1
        finally:
            capture.release()

    finally:
        video_path.unlink(missing_ok=True)
    if not records or last_image is None:
        raise ValueError("Video không có khung hình phù hợp để phân tích.")
    return pd.DataFrame(records), last_image
