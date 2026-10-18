"""Đánh giá lại đúng bộ suy luận ONNX của ứng dụng trên SCUT-HEAD đã làm sạch."""
import argparse
import json

import cv2
import numpy as np
import pandas as pd

from detection_metrics import match_grid, ap
from model_store import ROOT, DATA, NAMES, open_model, settings

OUT = ROOT / "evaluation"
GRID = [n / 100 for n in range(5, 96, 5)]


def examples(split):
    pattern = "PartA_*.jpg" if split == "val" else "*.jpg"
    files = sorted((DATA / "images" / split).glob(pattern))
    expected = {"val": 400, "test_a": 500, "test_b": 493}
    if len(files) != expected[split]:
        raise ValueError(f"{split} thiếu ảnh. Cần đúng bộ dữ liệu Final.")
    for path in files:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        label = DATA / "labels" / split / (path.stem + ".txt")
        boxes = np.loadtxt(label, ndmin=2)
        if image is None or boxes.shape[1] != 5 or (boxes[:, 0] != 0).any():
            raise ValueError(f"Kiểm tra ảnh và nhãn {path.name}")
        xyxy = boxes[:, 1:] * np.tile(image.shape[1::-1], 2)
        xyxy[:, :2] -= xyxy[:, 2:] / 2
        xyxy[:, 2:] += xyxy[:, :2]
        yield path.name, image, xyxy


def summarize(frame):
    # Mỗi hàng là một ảnh. Lấy trị tuyệt đối trước khi tính MAE để thừa và thiếu không bù nhau.
    diff = frame.pred - frame.truth
    tp = int(frame.tp.sum())
    return dict(n=len(diff), truth=int(frame.truth.sum()), pred=int(frame.pred.sum()),
                mae=float(diff.abs().mean()), rmse=float(np.sqrt((diff**2).mean())),
                exact=int((diff == 0).sum()), within5=int((diff.abs() <= 5).sum()),
                under=int((diff < 0).sum()), over=int((diff > 0).sum()),
                tp=tp, fp=int(frame.pred.sum()-tp), fn=int(frame.truth.sum()-tp),
                precision=tp / max(1, int(frame.pred.sum())), recall=tp / int(frame.truth.sum()))


def evaluate(key):
    model = open_model(key)
    spec = settings(key)
    rows = []
    for k, (name, image, gt) in enumerate(examples("val"), 1):
        boxes, _ = model.infer(image, iou=spec["nms_iou"])
        hits = match_grid(boxes, gt)[:, 0]
        # Thử nhiều ngưỡng trên cùng các khung của ảnh hiệu chỉnh, mỗi ngưỡng cho một số đếm.
        for t in GRID:
            selected = boxes[:, 4] > t
            rows.append((name, t, len(gt), int(selected.sum()), int(hits[selected].sum())))
        if k % 100 == 0:
            print(key, "val", k, flush=True)
    outputs = pd.DataFrame(rows, columns=["image", "threshold", "truth", "pred", "tp"])
    outputs.to_csv(OUT / f"{key}_val.csv", index=False)
    grid = [dict(threshold=t, **summarize(g)) for t, g in outputs.groupby("threshold")]
    pd.DataFrame(grid).to_csv(OUT / f"{key}_grid.csv", index=False)
    best = min(grid, key=lambda x: (x["mae"], x["rmse"], -x["threshold"]))
    # Không tự đổi cấu hình app khi kết quả hiệu chỉnh khác cấu hình đã chốt.
    threshold = spec["threshold"]
    print(key, "val minimum", best, "locked", threshold, flush=True)
    result = dict(sha256=spec["sha256"], threshold=threshold, nms=spec["nms_iou"],
                  validation=next(r for r in grid if r["threshold"] == threshold))
    for split in ["test_a", "test_b"]:
        records, scores, matches = [], [], []
        for k, (name, image, gt) in enumerate(examples(split), 1):
            # Hạ sàn xuống 0,001 cho AP. NMS ưu tiên điểm lớn nên không thay đổi các hộp trên ngưỡng.
            boxes, _ = model.infer(image, iou=spec["nms_iou"], min_score=0.001)
            match = match_grid(boxes, gt)
            matches.append(match)
            scores.append(boxes[:, 4])
            keep = boxes[:, 4] > threshold
            records.append((name, len(gt), int(keep.sum()), int(match[keep, 0].sum())))
            if k % 100 == 0:
                print(key, split, k, flush=True)
        frame = pd.DataFrame(records, columns=["image", "truth", "pred", "tp"])
        frame.to_csv(OUT / f"{key}_{split}.csv", index=False)
        summary = summarize(frame)
        values = ap(np.concatenate(scores), np.concatenate(matches), summary["truth"])
        summary.update(ap50=float(values[0]), ap50_95=float(values.mean()))
        result[split] = summary
        print(key, split, summary, flush=True)
    (OUT / f"{key}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(NAMES) + ["both"], default="both")
    arg = parser.parse_args().model
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    for key in (["finetuned", "baseline_frozen"] if arg == "both" else [arg]):
        evaluate(key)
