import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from convert_voc import convert_annotation, main as convert_dataset


class VocConversionTests(unittest.TestCase):
    def test_converts_valid_head_box_to_normalized_yolo_coordinates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            annotation = Path(temp_dir) / "sample.xml"
            annotation.write_text(
                "<annotation><object><name>person</name><bndbox>"
                "<xmin>10</xmin><ymin>20</ymin><xmax>30</xmax><ymax>60</ymax>"
                "</bndbox></object></annotation>",
                encoding="utf-8",
            )
            self.assertEqual(
                convert_annotation(annotation, 100, 100),
                (["0 0.200000 0.400000 0.200000 0.400000"], 0, True),
            )

    def test_rejects_non_head_class_and_out_of_bounds_boxes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            annotation = Path(temp_dir) / "sample.xml"
            annotation.write_text(
                "<annotation><object><name>pedestrian</name><bndbox>"
                "<xmin>10</xmin><ymin>20</ymin><xmax>30</xmax><ymax>60</ymax>"
                "</bndbox></object></annotation>",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                convert_annotation(annotation, 100, 100)

            annotation.write_text(
                "<annotation><object><name>person</name><bndbox>"
                "<xmin>10</xmin><ymin>20</ymin><xmax>130</xmax><ymax>60</ymax>"
                "</bndbox></object></annotation>",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                convert_annotation(annotation, 100, 100)

    def test_skips_zero_area_boxes_and_reports_the_count(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            annotation = Path(temp_dir) / "sample.xml"
            annotation.write_text(
                "<annotation>"
                "<object><name>person</name><bndbox>"
                "<xmin>5</xmin><ymin>5</ymin><xmax>5</xmax><ymax>8</ymax>"
                "</bndbox></object>"
                "<object><name>person</name><bndbox>"
                "<xmin>10</xmin><ymin>10</ymin><xmax>30</xmax><ymax>40</ymax>"
                "</bndbox></object>"
                "</annotation>",
                encoding="utf-8",
            )
            self.assertEqual(
                convert_annotation(annotation, 100, 100),
                (["0 0.200000 0.250000 0.200000 0.300000"], 1, True),
            )

    def test_builds_separate_train_validation_and_test_splits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            annotations = root / "annotations"
            images.mkdir()
            annotations.mkdir()
            manifest = root / "manifest.csv"
            rows = []
            for index, split in enumerate(("train", "val", "test_a", "test_b")):
                image_path = images / f"{split}.png"
                annotation_path = annotations / f"{split}.xml"
                Image.new("RGB", (20, 20), (index * 40, 0, 0)).save(image_path)
                annotation_path.write_text(
                    "<annotation><object><name>person</name><bndbox>"
                    "<xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>10</ymax>"
                    "</bndbox></object></annotation>",
                    encoding="utf-8",
                )
                rows.append({
                    "split": split,
                    "image": f"images/{split}.png",
                    "annotation": f"annotations/{split}.xml",
                })
            with manifest.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=["split", "image", "annotation"])
                writer.writeheader()
                writer.writerows(rows)

            output = root / "converted"
            previous_argv = sys.argv
            try:
                sys.argv = [
                    "convert_voc.py",
                    "--manifest", str(manifest),
                    "--output", str(output),
                ]
                convert_dataset()
            finally:
                sys.argv = previous_argv

            audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["images_by_split"]["train"], 1)
            self.assertEqual(audit["images_by_split"]["test_a"], 1)
            self.assertEqual(audit["images_by_split"]["test_b"], 1)
            self.assertTrue((output / "data_part_a.yaml").is_file())
            self.assertTrue((output / "data_part_b.yaml").is_file())
            self.assertTrue((output / "test_a_manifest.csv").is_file())
            self.assertTrue((output / "test_b_manifest.csv").is_file())
            self.assertEqual(audit["unique_image_contents"], 4)

    def test_rejects_byte_identical_images_across_splits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            annotations = root / "annotations"
            images.mkdir()
            annotations.mkdir()
            source_image = images / "source.png"
            Image.new("RGB", (20, 20), "white").save(source_image)
            duplicate_image = images / "duplicate.png"
            duplicate_image.write_bytes(source_image.read_bytes())
            annotation = annotations / "head.xml"
            annotation.write_text(
                "<annotation><object><name>person</name><bndbox>"
                "<xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>10</ymax>"
                "</bndbox></object></annotation>",
                encoding="utf-8",
            )
            manifest = root / "manifest.csv"
            rows = [
                {"split": "train", "image": "images/source.png", "annotation": "annotations/head.xml"},
                {"split": "val", "image": "images/duplicate.png", "annotation": "annotations/head.xml"},
            ]
            with manifest.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=["split", "image", "annotation"])
                writer.writeheader()
                writer.writerows(rows)

            previous_argv = sys.argv
            try:
                sys.argv = [
                    "convert_voc.py",
                    "--manifest", str(manifest),
                    "--output", str(root / "converted"),
                ]
                with self.assertRaisesRegex(ValueError, "trùng nội dung"):
                    convert_dataset()
            finally:
                sys.argv = previous_argv


if __name__ == "__main__":
    unittest.main()
