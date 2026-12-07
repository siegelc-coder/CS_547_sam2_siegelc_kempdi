import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    from create_mask_manifest import write_mask_manifest_template
    from test_sam import _ground_truth_mask, _image_path_key, read_mask_manifest
except ModuleNotFoundError as error:
    if error.name not in {"create_mask_manifest", "test_sam"}:
        raise
    from tools.create_mask_manifest import write_mask_manifest_template
    from tools.test_sam import _ground_truth_mask, _image_path_key, read_mask_manifest

import numpy as np
from PIL import Image


class MaskManifestTemplateTests(unittest.TestCase):
    def test_writes_rows_with_stable_hub_keys_and_relative_mask_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "image.png"
            Image.new("RGB", (4, 3)).save(image_path)
            detections = [
                SimpleNamespace(
                    bounding_box=[0.1, 0.2, 0.3, 0.4],
                    label="target",
                    mask=None,
                ),
                SimpleNamespace(
                    bounding_box=[0.5, 0.1, 0.2, 0.3],
                    label="other",
                    mask=None,
                ),
            ]
            sample = SimpleNamespace(
                id="temporary-fiftyone-id",
                row_idx=12,
                tags=["train"],
                filepath=str(image_path),
                get_field=lambda _: SimpleNamespace(detections=detections),
            )

            class Dataset:
                def iter_samples(self, progress=False):
                    return iter([sample])

            output_csv = root / "annotations" / "slake_masks.csv"
            mask_dir = root / "annotations" / "masks"
            count = write_mask_manifest_template(Dataset(), output_csv, mask_dir)

            self.assertEqual(count, 2)
            self.assertTrue(mask_dir.is_dir())
            with output_csv.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["detection_index"], "1")
            self.assertEqual(rows[0]["hub_split"], "train")
            self.assertEqual(rows[0]["row_idx"], "12")
            self.assertEqual(rows[0]["mask_path"], "masks/sample_000000_detection_000.png")
            self.assertEqual(rows[0]["image_path"], str(image_path.resolve()))
            self.assertEqual(rows[0]["bbox_width"], "0.3")

    

if __name__ == "__main__":
    unittest.main()
