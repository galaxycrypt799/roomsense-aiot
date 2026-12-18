"""Giao diện và phần đánh giá cùng dùng hai bản YOLOv8n đã kiểm tra mã tệp."""
from pathlib import Path
import hashlib
import json
from onnx_backend import load_detector

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "roomsense-aiot" / "models"
DATA = ROOT / "data" / "scut_yolo"
NAMES = {"finetuned": "YOLOv8n · Nhóm 6", "baseline_frozen": "YOLOv8n · Ban đầu"}


def settings(key):
    if key not in NAMES:
        raise ValueError("Tên mô hình không hợp lệ.")
    return json.loads((MODELS / "settings.json").read_text(encoding="utf-8"))[key]


def open_model(key):
    spec = settings(key)
    path = MODELS / f"{key}.onnx"
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(f"Sai mã SHA-256 của {path.name}. Hãy kiểm tra lại tệp mô hình.")
    return load_detector(path)
