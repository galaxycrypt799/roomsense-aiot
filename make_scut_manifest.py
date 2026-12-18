"""Build a combined manifest from the official SCUT-HEAD Pascal VOC archives."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET


PARTITIONS = (
    ("SCUT_HEAD_Part_A", "test_a"),
    ("SCUT_HEAD_Part_B", "test_b"),
)


def read_split_ids(split_file: Path) -> set[str]:
    if not split_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy danh sách split: {split_file}")
    ids = set(split_file.read_text(encoding="utf-8-sig").split())
    if not ids:
        raise ValueError(f"Danh sách split rỗng: {split_file}")
    return ids


def annotation_signature(annotation_path: Path) -> tuple[tuple[str, ...], ...]:
    root = ET.parse(annotation_path).getroot()
    boxes = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        if box is None:
            raise ValueError(f"Object without bndbox: {annotation_path}")
        boxes.append(tuple(
            (obj.findtext("name") or "").strip().lower()
            + ":"
            + (box.findtext(key) or "").strip()
            for key in ("xmin", "ymin", "xmax", "ymax")
        ))
    return tuple(sorted(boxes))


def build_rows(
    dataset_root: Path, manifest_parent: Path
) -> tuple[list[dict[str, str]], dict]:
    rows = []
    for folder, test_split in PARTITIONS:
        part_root = dataset_root / folder
        splits = {
            split: read_split_ids(part_root / "ImageSets" / "Main" / f"{split}.txt")
            for split in ("train", "val", "trainval", "test")
        }
        if splits["train"] & splits["val"]:
            raise ValueError(f"Train/validation overlap in {folder}.")
        if splits["train"] | splits["val"] != splits["trainval"]:
            raise ValueError(f"trainval list does not equal train + val in {folder}.")
        if (splits["trainval"] & splits["test"]) or (
            splits["train"] & splits["test"]
        ) or (splits["val"] & splits["test"]):
            raise ValueError(f"Official test overlaps train/validation in {folder}.")

        image_dir = part_root / "JPEGImages"
        annotation_dir = part_root / "Annotations"
        all_ids = splits["train"] | splits["val"] | splits["test"]
        if {path.stem for path in image_dir.glob("*.jpg")} != all_ids:
            raise ValueError(f"JPEG image set does not match split files in {folder}.")
        if {path.stem for path in annotation_dir.glob("*.xml")} != all_ids:
            raise ValueError(f"VOC annotation set does not match split files in {folder}.")

        for source_split, ids in (
            ("train", splits["train"]),
            ("val", splits["val"]),
            (test_split, splits["test"]),
        ):
            for image_id in sorted(ids):
                image_path = image_dir / f"{image_id}.jpg"
                annotation_path = annotation_dir / f"{image_id}.xml"
                rows.append({
                    "split": source_split,
                    "image": Path(os.path.relpath(image_path, manifest_parent)).as_posix(),
                    "annotation": Path(
                        os.path.relpath(annotation_path, manifest_parent)
                    ).as_posix(),
                })
    split_priority = {"test_a": 0, "test_b": 0, "train": 1, "val": 2}
    content_groups: dict[
        str, list[tuple[dict[str, str], tuple[tuple[str, ...], ...]]]
    ] = defaultdict(list)
    for row in rows:
        image_path = manifest_parent / row["image"]
        annotation_path = manifest_parent / row["annotation"]
        content_groups[hashlib.sha256(image_path.read_bytes()).hexdigest()].append(
            (row, annotation_signature(annotation_path))
        )

    unique_rows: list[dict[str, str]] = []
    duplicate_records = []
    removed_by_split: dict[str, int] = {}
    for image_hash, group in content_groups.items():
        if len(group) == 1:
            unique_rows.append(group[0][0])
            continue

        group = sorted(
            group,
            key=lambda record: (
                split_priority[record[0]["split"]],
                record[0]["split"],
                record[0]["image"],
            ),
        )
        test_splits = {
            row["split"]
            for row, _ in group
            if row["split"] in {"test_a", "test_b"}
        }
        if len(test_splits) > 1:
            raise ValueError(
                "The same image content appears in both official test domains: "
                f"{[row['image'] for row, _ in group]}."
            )
        annotations_match = all(
            signature == group[0][1] for _, signature in group[1:]
        )
        if not annotations_match:
            for row, _ in group:
                split = row["split"]
                removed_by_split[split] = removed_by_split.get(split, 0) + 1
            duplicate_records.append({
                "sha256": image_hash,
                "action": "excluded_all_due_to_annotation_conflict",
                "annotations_match": False,
                "excluded_images": [
                    {"image": row["image"], "split": row["split"]}
                    for row, _ in group
                ],
            })
            continue

        kept = group[0][0]
        unique_rows.append(kept)
        for row, _ in group[1:]:
            split = row["split"]
            removed_by_split[split] = removed_by_split.get(split, 0) + 1
            duplicate_records.append({
                "sha256": image_hash,
                "action": "kept_one_identical_annotation",
                "kept_image": kept["image"],
                "kept_split": kept["split"],
                "removed_image": row["image"],
                "removed_split": split,
                "annotations_match": True,
            })

    unique_rows.sort(
        key=lambda item: (
            split_priority[item["split"]],
            item["split"],
            item["image"],
        )
    )

    return unique_rows, {
        "duplicate_images_excluded_by_split": removed_by_split,
        "duplicate_image_records": duplicate_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Extracted root containing SCUT_HEAD_Part_A and SCUT_HEAD_Part_B.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output CSV; defaults to <dataset-root>/scut_manifest.csv.",
    )
    args = parser.parse_args()
    dataset_root = args.dataset_root.resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")
    output = args.output.resolve() if args.output else dataset_root / "scut_manifest.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, audit = build_rows(dataset_root, output.parent)
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["split", "image", "annotation"])
        writer.writeheader()
        writer.writerows(rows)
    audit_path = output.with_name(f"{output.stem}_audit.json")
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} image/annotation pairs to {output}")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
