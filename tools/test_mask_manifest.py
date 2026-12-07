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

    def test_manifest_uses_stable_hub_key_when_sample_id_changes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            mask_path = root / "mask.png"
            Image.fromarray(np.array([[0, 7], [7, 0]], dtype=np.uint8)).save(
                mask_path
            )
            manifest_path = root / "masks.csv"
            manifest_path.write_text(
                "sample_id,detection_index,mask_path,mask_value,hub_split,row_idx\n"
                "old-temporary-id,0,mask.png,7,train,12\n",
                encoding="utf-8",
            )
            masks = read_mask_manifest(manifest_path)
            ground_truth = _ground_truth_mask(
                SimpleNamespace(mask=None),
                "new-temporary-id",
                0,
                masks,
                (2, 2),
                "hub-row:train:12",
            )

        np.testing.assert_array_equal(ground_truth, [[False, True], [True, False]])

    def test_manifest_uses_image_path_when_hub_has_no_stable_row_fields(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            mask_path = root / "mask.png"
            source_image = root / "source.png"
            Image.new("RGB", (2, 2)).save(source_image)
            Image.fromarray(np.array([[0, 1], [1, 0]], dtype=np.uint8)).save(
                mask_path
            )
            manifest_path = root / "masks.csv"
            manifest_path.write_text(
                "sample_id,detection_index,mask_path,mask_value,image_path\n"
                f"old-temporary-id,0,mask.png,,{source_image.resolve()}\n",
                encoding="utf-8",
            )
            masks = read_mask_manifest(manifest_path)
            ground_truth = _ground_truth_mask(
                SimpleNamespace(mask=None),
                "new-temporary-id",
                0,
                masks,
                (2, 2),
                image_key=_image_path_key(str(source_image.resolve())),
            )

        np.testing.assert_array_equal(ground_truth, [[False, True], [True, False]])

    def test_template_does_not_overwrite_existing_annotations(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_csv = root / "slake_masks.csv"
            output_csv.write_text("existing annotations", encoding="utf-8")

            class Dataset:
                def iter_samples(self, progress=False):
                    return iter([])

            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                write_mask_manifest_template(
                    Dataset(), output_csv, root / "masks"
                )
            self.assertEqual(
                output_csv.read_text(encoding="utf-8"), "existing annotations"
            )


if __name__ == "__main__":
    unittest.main()
