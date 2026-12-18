"""YOLOv8n một lớp. Cùng một đường xử lý cho đánh giá và Streamlit."""
from pathlib import Path
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MIN_SCORE = 0.05
NMS_IOU = 0.70
MAX_BOXES = 300


def letterbox(bgr, size):
    """Giữ tỉ lệ, đệm xám thành hình vuông và đưa RGB về [0,1]."""
    height, width = bgr.shape[:2]
    ratio = min(size / width, size / height)
    w, h = round(width * ratio), round(height * ratio)
    if min(w, h) < 1:
        raise ValueError("Tỉ lệ dài/rộng của ảnh quá lớn.")
    left, top = (size - w) // 2, (size - h) // 2
    padded = np.full((size, size, 3), 114, dtype=np.uint8)
    padded[top:top+h, left:left+w] = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    blob = cv2.dnn.blobFromImage(padded, scalefactor=1/255, swapRB=True)
    return blob, ratio, left, top


def decode(raw, shape, ratio, left, top, iou, min_score=MIN_SCORE):
    # Mỗi hàng từ mạng là [tâm x, tâm y, rộng, cao, điểm lớp head].
    boxes = raw[0].T
    boxes = boxes[boxes[:, 4] > min_score]
    if not len(boxes):
        return np.empty((0, 5), dtype=np.float32)
    xywh = boxes[:, :4].copy()
    # OpenCV nhận góc trái trên, chiều rộng và chiều cao. Đổi từ tâm bằng cách trừ nửa kích thước.
    xywh[:, :2] -= xywh[:, 2:] / 2
    # NMS so các khung dự đoán với nhau. Ưu tiên điểm cao khi nhiều khung khoanh cùng một đầu.
    indices = cv2.dnn.NMSBoxes(xywh.tolist(), boxes[:, 4].tolist(), min_score, iou)
    keep = np.asarray(indices, dtype=int).ravel()[:MAX_BOXES]
    coords = xywh[keep]
    # Đổi rộng, cao thành góc phải dưới rồi bỏ đệm và chia cho tỉ lệ thu phóng để vẽ trên ảnh gốc.
    coords[:, 2:] += coords[:, :2]
    coords[:, [0, 2]] = ((coords[:, [0, 2]] - left) / ratio).clip(0, shape[1])
    coords[:, [1, 3]] = ((coords[:, [1, 3]] - top) / ratio).clip(0, shape[0])
    return np.column_stack((coords, boxes[keep, 4]))


class Detector:
    def __init__(self, path, threads=4):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        inputs = self.net.get_inputs()[0]
        self.name = inputs.name
        self.size = inputs.shape[-1]
        if self.net.get_outputs()[0].shape[1] != 5:
            raise ValueError("Cần mô hình YOLOv8 chỉ có một lớp head.")

    def infer(self, bgr, iou=NMS_IOU, min_score=MIN_SCORE):
        start = time.perf_counter()
        blob, ratio, left, top = letterbox(bgr, self.size)
        # Đây là dòng chạy mạng YOLO đã học. decode bên dưới xử lý các dự đoán của mạng.
        raw = self.net.run(None, {self.name: blob})[0]
        boxes = decode(raw, bgr.shape, ratio, left, top, iou, min_score)
        return boxes, (time.perf_counter() - start) * 1000


def above(boxes, threshold):
    if not MIN_SCORE <= threshold <= 1:
        raise ValueError("Ngưỡng phải nằm từ 0,05 đến 1.")
    return boxes[boxes[:, 4] > threshold]


def annotate(bgr, boxes, numbers=False):
    """Chỉ vẽ khung. Số thứ tự trên ảnh khớp dòng CSV, không phải ID con người."""
    result = bgr.copy()
    scale = max(1, round(max(result.shape[:2]) / 850))
    for index, (x1, y1, x2, y2, _) in enumerate(boxes, 1):
        a, b = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(result, a, b, (49, 235, 255), scale, cv2.LINE_AA)
        if numbers:
            cv2.putText(result, str(index), (a[0], max(a[1], 12*scale)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42 * scale, (0, 0, 0), 3*scale, cv2.LINE_AA)
            cv2.putText(result, str(index), (a[0], max(a[1], 12*scale)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42 * scale, (255, 255, 255), scale, cv2.LINE_AA)
    return result
