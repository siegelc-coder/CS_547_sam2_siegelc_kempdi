import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

try:
    from test_sam import (
        _ground_truth_mask,
        binary_iou,
        evaluate_dataset,
        read_mask_manifest,
        relative_box_to_xyxy,
    )
except ModuleNotFoundError as error:
    if error.name != "test_sam":
        raise
    from tools.test_sam import (
        _ground_truth_mask,
        binary_iou,
        evaluate_dataset,
        read_mask_manifest,
        relative_box_to_xyxy,
    )


class BoxPromptEvaluationTests(unittest.TestCase):
    def test_converts_relative_xywh_box_to_pixel_xyxy(self):
        box = relative_box_to_xyxy((0.25, 0.2, 0.5, 0.4), 200, 100)
        np.testing.assert_allclose(box, [50, 20, 150, 60])

    def test_computes_binary_mask_iou(self):
        prediction = np.array([[1, 1, 0], [0, 0, 0]], dtype=bool)
        ground_truth = np.array([[1, 0, 0], [0, 1, 0]], dtype=bool)
        self.assertEqual(binary_iou(prediction, ground_truth), 1 / 3)

    def test_loads_external_per_instance_mask(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            mask_path = root / "mask.png"
            Image.fromarray(
                np.array([[0, 7], [7, 0]], dtype=np.uint8)
            ).save(mask_path)
            manifest = root / "masks.csv"
            manifest.write_text(
                "sample_id,detection_index,mask_path,mask_value\n"
                "sample-a,0,mask.png,7\n",
                encoding="utf-8",
            )
            masks = read_mask_manifest(manifest)
            ground_truth = _ground_truth_mask(
                SimpleNamespace(mask=None),
                "sample-a",
                0,
                masks,
                (2, 2),
            )

        
if __name__ == "__main__":
    unittest.main()
