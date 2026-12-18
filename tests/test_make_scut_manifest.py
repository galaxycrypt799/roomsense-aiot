import tempfile
import unittest
from pathlib import Path

from make_scut_manifest import build_rows


class ScutManifestTests(unittest.TestCase):
    def test_builds_rows_from_official_non_overlapping_split_lists(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for part in ("SCUT_HEAD_Part_A", "SCUT_HEAD_Part_B"):
                part_root = root / part
                split_dir = part_root / "ImageSets" / "Main"
                image_dir = part_root / "JPEGImages"
                annotation_dir = part_root / "Annotations"
                split_dir.mkdir(parents=True)
                image_dir.mkdir()
                annotation_dir.mkdir()
                prefix = "A" if part.endswith("_A") else "B"
                split_ids = {
                    "train": {f"{prefix}_train"},
                    "val": {f"{prefix}_val"},
                    "trainval": {f"{prefix}_train", f"{prefix}_val"},
                    "test": {f"{prefix}_test"},
                }
                for split, image_ids in split_ids.items():
                    (split_dir / f"{split}.txt").write_text(
                        "\n".join(sorted(image_ids)) + "\n", encoding="utf-8"
                    )
                all_ids = set().union(*split_ids.values())
                for image_id in all_ids:
                    (image_dir / f"{image_id}.jpg").write_bytes(image_id.encode())
                    (annotation_dir / f"{image_id}.xml").write_text(
                        "<annotation><object><name>person</name><bndbox>"
                        "<xmin>1</xmin><ymin>1</ymin><xmax>5</xmax><ymax>5</ymax>"
                        "</bndbox></object></annotation>",
                        encoding="utf-8",
                    )

            rows, audit = build_rows(root, root)
            self.assertEqual(len(rows), 6)
            self.assertEqual(
                [row["split"] for row in rows].count("test_a"), 1
            )
            self.assertEqual(
                [row["split"] for row in rows].count("test_b"), 1
            )
            self.assertEqual(audit["duplicate_image_records"], [])

    def test_excludes_conflicts_and_deduplicates_matching_annotations(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            records = {
                "SCUT_HEAD_Part_A": {
                    "train": "train_a train_match",
                    "val": "val_a",
                    "trainval": "train_a train_match val_a",
                    "test": "test_a",
                },
                "SCUT_HEAD_Part_B": {
                    "train": "train_b",
                    "val": "val_b val_match",
                    "trainval": "train_b val_b val_match",
                    "test": "test_b test_match",
                },
            }
            for part, split_ids in records.items():
                part_root = root / part
                split_dir = part_root / "ImageSets" / "Main"
                image_dir = part_root / "JPEGImages"
                annotation_dir = part_root / "Annotations"
                split_dir.mkdir(parents=True)
                image_dir.mkdir()
                annotation_dir.mkdir()
                for split, ids in split_ids.items():
                    (split_dir / f"{split}.txt").write_text(ids + "\n", encoding="utf-8")
                for image_id in set(" ".join(split_ids.values()).split()):
                    (image_dir / f"{image_id}.jpg").write_bytes(image_id.encode())
                    (annotation_dir / f"{image_id}.xml").write_text(
                        "<annotation><object><name>person</name><bndbox>"
                        "<xmin>1</xmin><ymin>1</ymin><xmax>5</xmax><ymax>5</ymax>"
                        "</bndbox></object></annotation>",
                        encoding="utf-8",
                    )

            duplicate_train = root / "SCUT_HEAD_Part_A" / "JPEGImages" / "train_a.jpg"
            duplicate_test = root / "SCUT_HEAD_Part_B" / "JPEGImages" / "test_b.jpg"
            duplicate_test.write_bytes(duplicate_train.read_bytes())
            (root / "SCUT_HEAD_Part_B" / "Annotations" / "test_b.xml").write_text(
                "<annotation><object><name>person</name><bndbox>"
                "<xmin>1</xmin><ymin>1</ymin><xmax>6</xmax><ymax>5</ymax>"
                "</bndbox></object></annotation>",
                encoding="utf-8",
            )
            match_train = root / "SCUT_HEAD_Part_A" / "JPEGImages" / "train_match.jpg"
            match_val = root / "SCUT_HEAD_Part_B" / "JPEGImages" / "val_match.jpg"
            match_val.write_bytes(match_train.read_bytes())
            rows, audit = build_rows(root, root)
            image_rows = {row["image"] for row in rows}
            self.assertNotIn("SCUT_HEAD_Part_A/JPEGImages/train_a.jpg", image_rows)
            self.assertNotIn("SCUT_HEAD_Part_B/JPEGImages/test_b.jpg", image_rows)
            self.assertIn("SCUT_HEAD_Part_A/JPEGImages/train_match.jpg", image_rows)
            self.assertNotIn("SCUT_HEAD_Part_B/JPEGImages/val_match.jpg", image_rows)
            self.assertEqual(audit["duplicate_images_excluded_by_split"]["train"], 1)
            self.assertEqual(audit["duplicate_images_excluded_by_split"]["test_b"], 1)
            self.assertEqual(audit["duplicate_images_excluded_by_split"]["val"], 1)
            self.assertEqual(len(audit["duplicate_image_records"]), 2)
            self.assertEqual(
                audit["duplicate_image_records"][0]["action"],
                "excluded_all_due_to_annotation_conflict",
            )
            self.assertEqual(
                audit["duplicate_image_records"][1]["action"],
                "kept_one_identical_annotation",
            )

    def test_rejects_overlapping_official_test_split(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            part_root = root / "SCUT_HEAD_Part_A"
            split_dir = part_root / "ImageSets" / "Main"
            split_dir.mkdir(parents=True)
            (part_root / "JPEGImages").mkdir()
            (part_root / "Annotations").mkdir()
            for split, values in {
                "train": ["train"],
                "val": ["val"],
                "trainval": ["train", "val"],
                "test": ["train"],
            }.items():
                (split_dir / f"{split}.txt").write_text(
                    "\n".join(values) + "\n", encoding="utf-8"
                )
            for image_id in ("train", "val"):
                (part_root / "JPEGImages" / f"{image_id}.jpg").touch()
                (part_root / "Annotations" / f"{image_id}.xml").touch()

            with self.assertRaisesRegex(ValueError, "overlaps"):
                build_rows(root, root)


if __name__ == "__main__":
    unittest.main()
