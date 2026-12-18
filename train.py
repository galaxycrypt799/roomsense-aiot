"""Train YOLOv8 on the train split and select checkpoints using validation only."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "yolov8n.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Ultralytics data.yaml.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="GPU id, cpu, or omit for automatic selection.")
    parser.add_argument("--name", default="roomsense_head")
    parser.add_argument("--freeze", type=int, default=0, help="Số lớp đầu được đóng băng; 0 để fine-tune toàn bộ.")
    parser.add_argument("--export-onnx", action="store_true",
                        help="Xuất best.onnx cỡ 640 cạnh best.pt sau khi học.")
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(f"Không tìm thấy data.yaml: {args.data}")
    if not args.weights.is_file():
        raise FileNotFoundError(f"Không tìm thấy weights: {args.weights}")
    if args.epochs < 1 or args.imgsz < 32 or args.batch < 1 or args.freeze < 0:
        raise ValueError("epochs, imgsz và batch phải là số dương hợp lệ.")
    data_config = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    if not isinstance(data_config, dict) or not data_config.get("train") or not data_config.get("val"):
        raise ValueError("data.yaml phải khai báo riêng các split `train` và `val`.")

    model = YOLO(str(args.weights))
    train_options = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": 42,
        "deterministic": True,
        "project": str(ROOT / "runs" / "detect"),
        "name": args.name,
        "exist_ok": False,
    }
    if args.freeze:
        train_options["freeze"] = args.freeze
    if args.device:
        train_options["device"] = args.device
    # Mỗi lượt học dùng ảnh và nhãn trong tập train để cập nhật trọng số.
    # Tệp best.pt được lưu cho lần chạy này. Ứng dụng đọc tệp ONNX đã xuất riêng.
    training = model.train(**train_options)
    best_weights = Path(training.save_dir) / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint sau train: {best_weights}")

    print(f"Best checkpoint: {best_weights}")
    if args.export_onnx:
        # Xuất cạnh lần học mới để giữ nguyên mô hình đang dùng trên web.
        exported = YOLO(str(best_weights)).export(
            format="onnx", imgsz=640, dynamic=False, simplify=False, nms=False, device="cpu"
        )
        print(f"ONNX: {exported}")


if __name__ == "__main__":
    main()
