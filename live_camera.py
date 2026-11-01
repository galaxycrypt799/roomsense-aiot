"""WebRTC frame processing for live classroom counting."""
from __future__ import annotations

from collections.abc import Callable

import av
import cv2
import numpy as np

from onnx_backend import HeadDetector, select_heads
from occupancy import OccupancyThresholds, classify_room_state


def detect_frame(
    model: HeadDetector,
    frame_bgr: np.ndarray,
    confidence: float,
    nms_iou: float,
) -> tuple[int, float, float, np.ndarray]:
    boxes, inference_ms = model.infer(frame_bgr, iou=nms_iou)
    selected = select_heads(boxes, confidence)
    count = len(selected)
    mean_confidence = float(selected[:, 4].mean()) if count else 0.0
    annotated_bgr = frame_bgr.copy()
    thickness = max(1, round(max(frame_bgr.shape[:2]) / 850))
    for x1, y1, x2, y2, _ in selected:
        cv2.rectangle(
            annotated_bgr,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (49, 235, 255),
            thickness,
            cv2.LINE_AA,
        )
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    return count, mean_confidence, inference_ms, annotated_rgb


def make_live_video_callback(
    model: HeadDetector,
    confidence: float,
    nms_iou: float,
    capacity: int,
    thresholds: OccupancyThresholds,
) -> Callable[[av.VideoFrame], av.VideoFrame]:
    state_labels = {
        "Trống": "Trong",
        "Ít người": "It nguoi",
        "Đang sử dụng": "Dang su dung",
        "Đông/đầy": "Dong/day",
    }

    def process_frame(frame: av.VideoFrame) -> av.VideoFrame:
        frame_bgr = frame.to_ndarray(format="bgr24")
        count, _, _, annotated_rgb = detect_frame(
            model, frame_bgr, confidence, nms_iou
        )
        annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
        occupancy_percent = count / capacity * 100
        state = classify_room_state(count, capacity, thresholds)
        text = (
            f"So nguoi: {count} | {occupancy_percent:.1f}% | "
            f"{state_labels[state]}"
        )

        font_scale = max(0.35, min(0.65, annotated_bgr.shape[1] / 1000))
        thickness = max(1, round(font_scale * 2))
        (text_width, text_height), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        panel_height = min(annotated_bgr.shape[0], text_height + 16)
        cv2.rectangle(
            annotated_bgr,
            (0, 0),
            (min(annotated_bgr.shape[1] - 1, text_width + 16), panel_height),
            (25, 25, 25),
            cv2.FILLED,
        )
        cv2.putText(
            annotated_bgr,
            text,
            (8, min(panel_height - 4, text_height + 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

        output = av.VideoFrame.from_ndarray(annotated_bgr, format="bgr24")
        output.pts = frame.pts
        output.time_base = frame.time_base
        return output

    return process_frame
