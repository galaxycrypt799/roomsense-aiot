"""Chạy trên ảnh bổ sung sau huấn luyện. Không lấy dự đoán làm nhãn."""
import csv
from onnx_backend import select_heads
from model_store import ROOT, MODELS, NAMES, open_model, settings
from photos import read_photo, school_samples

DEST = ROOT / "evaluation" / "school"
PREDICTIONS = DEST / "predictions.csv"


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    images = school_samples()
    if not images:
        raise ValueError("Cần có ảnh trong thư mục anh test.")
    rows = []
    for key in NAMES:
        if not (MODELS / f"{key}.onnx").exists():
            continue
        model = open_model(key)
        config = settings(key)
        for index, (digest, path) in enumerate(images.items(), 1):
            frame = read_photo(path.read_bytes())
            boxes, elapsed = model.infer(frame, iou=config["nms_iou"])
            threshold = config["threshold"]
            count = len(select_heads(boxes, threshold))
            rows.append([index, path.name, digest, key, config["sha256"], threshold, count, round(elapsed, 1)])
    with PREDICTIONS.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "file", "sha256", "model", "model_sha256", "threshold", "pred", "ms"])
        writer.writerows(rows)
    print(len(images), "ảnh riêng biệt.", len(rows), "kết quả trong", PREDICTIONS)


if __name__ == "__main__":
    run()
