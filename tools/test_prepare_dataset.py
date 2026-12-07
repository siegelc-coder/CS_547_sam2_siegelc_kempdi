import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

try:
    from prepare_dataset import convert_dataset, main
except ModuleNotFoundError as error:
    if error.name != "prepare_dataset":
        raise
    from tools.prepare_dataset import convert_dataset, main


class PrepareDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_manifest(self, rows):
        manifest = self.root / "manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "image",
                    "mask",
                    "split",
                    "sequence",
                    "frame",
                    "object_id",
                    "mask_value",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)
        return manifest

    def _write_image(self, name, color=(20, 40, 60)):
        path = self.root / name
        Image.new("RGB", (4, 3), color).save(path)
        return path

    def _write_mask(self, name, values):
        path = self.root / name
        Image.fromarray(np.asarray(values, dtype=np.uint8)).save(path)
        return path

    def test_converts_indexed_masks_and_writes_sam2_layout(self):
        self._write_image("frame_a.png")
        self._write_mask(
            "labels_a.png",
            [[0, 0, 2, 2], [0, 3, 3, 2], [0, 0, 0, 0]],
        )
        manifest = self._write_manifest(
            [
                {
                    "image": "frame_a.png",
                    "mask": "labels_a.png",
                    "split": "train",
                    "sequence": "clip",
                    "frame": "12",
                }
            ]
        )

        output = self.root / "converted"
        convert_dataset(manifest, output)

        image_path = output / "train" / "JPEGImages" / "clip" / "00000.jpg"
        mask_path = output / "train" / "Annotations" / "clip" / "00000.png"
        self.assertTrue(image_path.is_file())
        with Image.open(mask_path) as converted_mask:
            self.assertEqual(converted_mask.mode, "P")
            mask = np.asarray(converted_mask)
        self.assertEqual(set(np.unique(mask)), {0, 1, 2})
        self.assertEqual(
            (output / "train" / "file_list.txt").read_text(encoding="utf-8"),
            "clip\n",
        )
        self.assertIn("12", (output / "train" / "frame_map.csv").read_text(encoding="utf-8"))

    def test_converts_per_object_binary_masks_consistently_across_frames(self):
        for frame in (0, 1):
            self._write_image(f"frame_{frame}.png")
        self._write_mask("object_a_0.png", [[1, 0, 0, 0]] * 3)
        self._write_mask("object_b_0.png", [[0, 1, 0, 0]] * 3)
        self._write_mask("object_a_1.png", [[0, 0, 1, 0]] * 3)
        self._write_mask("object_b_1.png", [[0, 0, 0, 1]] * 3)
        manifest = self._write_manifest(
            [
                {
                    "image": f"frame_{frame}.png",
                    "mask": f"object_{obj}_{frame}.png",
                    "split": "val",
                    "sequence": "clip",
                    "frame": str(frame),
                    "object_id": obj,
                }
                for frame in (0, 1)
                for obj in ("a", "b")
            ]
        )

        output = self.root / "converted"
        convert_dataset(manifest, output)

        first = np.asarray(
            Image.open(output / "val" / "Annotations" / "clip" / "00000.png")
        )
        second = np.asarray(
            Image.open(output / "val" / "Annotations" / "clip" / "00001.png")
        )
        self.assertEqual(first[0, 0], second[0, 2])
        self.assertEqual(first[0, 1], second[0, 3])
        self.assertNotEqual(first[0, 0], first[0, 1])

    def test_rejects_overlapping_different_objects(self):
        self._write_image("frame.png")
        self._write_mask("object_a.png", [[1, 0, 0, 0]] * 3)
        self._write_mask("object_b.png", [[1, 0, 0, 0]] * 3)
        manifest = self._write_manifest(
            [
                {
                    "sample_id": "frame.jpg",
                    "mask": f"object_{obj}.png",
                    "sequence": "clip",
                    "object_id": obj,
                }
                for obj in ("a", "b")
            ]
        )

        with self.assertRaisesRegex(ValueError, "Overlapping masks"):
            convert_dataset(manifest, self.root / "converted")

    def test_running_without_arguments_opens_manifest_picker(self):    
        with (
            patch("tkinter.Tk") as tk_constructor,
            patch("tkinter.filedialog.askopenfilename", return_value=""),
            patch.object(sys, "argv", ["prepare_dataset.py"]),
        ):
            with self.assertRaises(SystemExit) as exit_info:
                main()

        self.assertEqual(exit_info.exception.code, 0)
        
        
        tk_constructor.return_value.withdraw.assert_called_once()
        tk_constructor.return_value.destroy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
