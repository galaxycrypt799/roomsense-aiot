"""Đọc ảnh mới, tìm mẫu trên máy và đối chiếu nhãn khi có."""
from io import BytesIO
import cv2
import numpy as np
from PIL import Image, ImageOps
from model_store import DATA, ROOT

# Bản công khai chỉ có ảnh mẫu, không kèm cấu hình bìa của lớp.
_COVER = ROOT / "slides/cover.txt"
COVER_NAME = _COVER.read_text(encoding="utf8").strip() if _COVER.is_file() else ""

LOCAL_SAMPLES = {
    "01180": "Lớp gần ngưỡng đông",
    "00396": "Kiểm tra vị trí từng khung",
    "01262": "Lớp ít người",
    "01957": "Lớp đông",
}


def samples():
    choices = {}
    for number, title in LOCAL_SAMPLES.items():
        path = next((DATA / "images/val").glob(f"PartA_{number}_*.jpg"), None)
        if path:
            label = DATA / "labels/val" / (path.stem + ".txt")
            if label.is_file():
                choices[f"{number} · {title}"] = (path, label)
    for name, title in [("talk", "Buổi trao đổi tại NASA"), ("hall", "Hội trường NASA")]:
        path = ROOT / "assets" / f"{name}.jpg"
        if path.exists():
            choices[title] = (path, None)
    return choices


def read_photo(raw):
    if len(raw) > 20 * 1024**2:
        raise ValueError("Hãy chọn ảnh nhỏ hơn 20 MB.")
    with Image.open(BytesIO(raw)) as image:
        if image.width * image.height > 25_000_000:
            raise ValueError("Hãy thu nhỏ ảnh xuống dưới 25 triệu điểm ảnh.")
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def label_boxes(path, shape):
    rows = np.loadtxt(path, ndmin=2)
    xywh = rows[:, 1:] * np.tile(shape[1::-1], 2)
    xywh[:, :2] -= xywh[:, 2:] / 2
    xywh[:, 2:] += xywh[:, :2]
    return xywh


def draw_boxes(bgr, boxes, numbers=True, color=(49, 235, 255)):
    canvas = bgr.copy()
    width = max(2, round(max(canvas.shape[:2]) / 700))
    for i, row in enumerate(boxes, 1):
        x, y, right, bottom = map(int, row[:4])
        cv2.rectangle(canvas, (x, y), (right, bottom), color, width, cv2.LINE_AA)
        if numbers:
            pos = (x, max(y - 3, 8 * width))
            for ink, stroke in [((0, 0, 0), width + 2), ((255, 255, 255), max(1, width - 1))]:
                cv2.putText(canvas, str(i), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.23 * width, ink, stroke, cv2.LINE_AA)
    return canvas

def school_samples(folder=ROOT / "anh test"):
    """Một ảnh cho mỗi nội dung. Không đổi tên hoặc xoá tệp gốc."""
    import hashlib
    if not folder.is_dir():
        return {}
    unique = {}
    for path in sorted(folder.iterdir(), key=lambda p: (" (1)" in p.name, p.name)):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            unique.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), path)
    return unique
