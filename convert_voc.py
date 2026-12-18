"""Convert a reviewed Pascal VOC manifest into a one-class YOLO dataset."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image


SPLITS = {"train", "val", "test_a", "test_b"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def convert_annotation(
    annotation_path: Path,
    image_width: int,
    image_height: int,
    class_name: str = "person",
) -> tuple[list[str], int, bool]:
    root = ET.parse(annotation_path).getroot()
    lines = []
    skipped_degenerate_boxes = 0
    size = root.find("size")
    declared_width = size.findtext("width") if size is not None else None
    declared_height = size.findtext("height") if size is not None else None
    dimensions_mismatch = True
    if declared_width and declared_height:
        try:
            dimensions_mismatch = (
                int(declared_width) != image_width
                or int(declared_height) != image_height
            )
        except ValueError as exc:
            raise ValueError(f"{annotation_path}: invalid declared image size.") from exc

    for object_index, obj in enumerate(root.findall("object"), 1):
        label = (obj.findtext("name") or "").strip().lower()
        if label != class_name.lower():
            raise ValueError(
                f"{annotation_path}: object {object_index} is {label!r}, "
                f"expected {class_name!r}."
            )
        box = obj.find("bndbox")
        if box is None:
            raise ValueError(f"{annotation_path}: object {object_index} has no bndbox.")
        try:
            xmin = float(box.findtext("xmin", ""))
            ymin = float(box.findtext("ymin", ""))
            xmax = float(box.findtext("xmax", ""))
            ymax = float(box.findtext("ymax", ""))
        except ValueError as exc:
            raise ValueError(
                f"{annotation_path}: object {object_index} has invalid coordinates."
            ) from exc
        if xmin == xmax or ymin == ymax:
            skipped_degenerate_boxes += 1
            continue
        if not (0 <= xmin < xmax <= image_width and 0 <= ymin < ymax <= image_height):
            raise ValueError(
                f"{annotation_path}: object {object_index} box is outside "
                f"{image_width}x{image_height}."
            )

        center_x = (xmin + xmax) / (2 * image_width)
        center_y = (ymin + ymax) / (2 * image_height)
        width = (xmax - xmin) / image_width
        height = (ymax - ymin) / image_height
        lines.append(
            f"0 {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}"
        )
    return lines, skipped_degenerate_boxes, dimensions_mismatch


def resolve_source(base_dir: Path, value: str, column: str) -> Path:
    if not value or not value.strip():
        raise ValueError(f"Manifest column {column} cannot be empty.")
    source = Path(value)
    if not source.is_absolute():
        source = base_dir / source
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"{column} not found: {source}")
    return source


def write_data_yaml(path: Path, dataset_root: Path, test_split: str) -> None:
    config = {
        # Không ghi đường dẫn máy cá nhân. YAML nằm cạnh thư mục images.
        "train": "images/train",
        "val": "images/val",
        "test": f"images/{test_split}",
        "nc": 1,
        "names": ["head"],
    }
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="CSV columns: split,image,annotation; paths may be relative to the CSV.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--class-name",
        default="person",
        help="Tên lớp trong VOC XML; source SCUT-HEAD uses `person` for head boxes.",
    )
    args = parser.parse_args()
    if not args.manifest.is_file():
        raise FileNotFoundError(f"Không tìm thấy manifest: {args.manifest}")
    if args.output.exists() and (
        not args.output.is_dir() or any(args.output.iterdir())
    ):
        raise FileExistsError(f"Thư mục output không rỗng: {args.output}")

    args.output.mkdir(parents=True, exist_ok=True)
    source_base = args.manifest.resolve().parent
    seen_sources: dict[Path, str] = {}
    seen_content: dict[str, str] = {}
    split_images: Counter[str] = Counter()
    split_objects: Counter[str] = Counter()
    skipped_degenerate_boxes: Counter[str] = Counter()
    declared_dimension_mismatches: Counter[str] = Counter()
    duplicate_contents_within_split: Counter[str] = Counter()
    test_manifests: dict[str, list[dict[str, int | str]]] = {
        "test_a": [],
        "test_b": [],
    }

    with args.manifest.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"split", "image", "annotation"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Manifest cần các cột split,image,annotation.")

        for row_number, row in enumerate(reader, 2):
            split = (row["split"] or "").strip().lower()
            if split not in SPLITS:
                raise ValueError(
                    f"{args.manifest}:{row_number}: split phải là {sorted(SPLITS)}."
                )
            image_path = resolve_source(source_base, row["image"], "image")
            annotation_path = resolve_source(source_base, row["annotation"], "annotation")
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(f"Unsupported image extension: {image_path}")
            previous_split = seen_sources.get(image_path)
            if previous_split is not None:
                raise ValueError(
                    f"Ảnh xuất hiện lặp trong manifest: {image_path} "
                    f"({previous_split}, {split})."
                )
            seen_sources[image_path] = split
            image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
            previous_content_split = seen_content.get(image_hash)
            if previous_content_split is not None and previous_content_split != split:
                raise ValueError(
                    f"Ảnh trùng nội dung qua manifest rows: {image_path} "
                    f"({previous_content_split}, {split})."
                )
            if previous_content_split == split:
                duplicate_contents_within_split[split] += 1
            else:
                seen_content[image_hash] = split

            with Image.open(image_path) as image:
                image_width, image_height = image.size
            labels, skipped_boxes, dimensions_mismatch = convert_annotation(
                annotation_path, image_width, image_height, args.class_name
            )
            skipped_degenerate_boxes[split] += skipped_boxes
            declared_dimension_mismatches[split] += dimensions_mismatch

            source_key = row["image"].replace("\\", "/").strip()
            suffix = hashlib.sha256(source_key.encode("utf-8")).hexdigest()[:12]
            output_stem = f"{image_path.stem}_{suffix}"
            image_output = args.output / "images" / split / f"{output_stem}{image_path.suffix.lower()}"
            label_output = args.output / "labels" / split / f"{output_stem}.txt"
            image_output.parent.mkdir(parents=True, exist_ok=True)
            label_output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, image_output)
            label_output.write_text(
                "\n".join(labels) + ("\n" if labels else ""),
                encoding="utf-8",
            )

            split_images[split] += 1
            split_objects[split] += len(labels)
            if split in test_manifests:
                test_manifests[split].append({
                    "image_path": str(image_output.resolve()),
                    "true_count": len(labels),
                })

    if not split_images["train"] or not split_images["val"]:
        raise ValueError("Manifest phải có ít nhất một ảnh train và một ảnh val.")
    if not split_images["test_a"] or not split_images["test_b"]:
        raise ValueError("Manifest phải giữ riêng test_a và test_b.")

    write_data_yaml(args.output / "data_part_a.yaml", args.output, "test_a")
    write_data_yaml(args.output / "data_part_b.yaml", args.output, "test_b")
    for split, rows in test_manifests.items():
        manifest_path = args.output / f"{split}_manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=["image_path", "true_count"])
            writer.writeheader()
            writer.writerows(rows)

    audit = {
        "class_name": args.class_name,
        "images_by_split": dict(split_images),
        "objects_by_split": dict(split_objects),
        "degenerate_boxes_skipped_by_split": dict(skipped_degenerate_boxes),
        "xml_dimension_mismatches_by_split": dict(declared_dimension_mismatches),
        "duplicate_contents_within_split": dict(duplicate_contents_within_split),
        "source_images": len(seen_sources),
        "unique_image_contents": len(seen_content),
    }
    (args.output / "audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
