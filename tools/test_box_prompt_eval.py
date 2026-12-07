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
        _preflight_masks,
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
        _preflight_masks,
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

        np.testing.assert_array_equal(ground_truth, [[False, True], [True, False]])

    def test_runs_box_prediction_and_records_instance_iou(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "image.png"
            Image.new("RGB", (4, 3)).save(image_path)
            ground_truth = np.zeros((3, 4), dtype=bool)
            ground_truth[1, 1:3] = True
            detection = SimpleNamespace(
                mask=ground_truth,
                bounding_box=[0.25, 1 / 3, 0.5, 1 / 3],
                label="target",
            )
            sample = SimpleNamespace(
                id="sample-a",
                filepath=str(image_path),
                get_field=lambda _: SimpleNamespace(detections=[detection]),
            )

            class Dataset:
                def iter_samples(self, progress=False):
                    return iter([sample])

            class Predictor:
                def set_image(self, image):
                    self.image_shape = image.shape[:2]

                def predict(self, box, multimask_output, normalize_coords):
                    self.box = box
                    self.normalize_coords = normalize_coords
                    self.multimask_output = multimask_output
                    return ground_truth[None, ...], np.array([1.0]), np.empty(0)

            predictor = Predictor()
            rows = evaluate_dataset(Dataset(), predictor, torch.device("cpu"), "detections", {})

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["iou"], 1.0)
        np.testing.assert_allclose(predictor.box, [1, 1, 3, 2])
        self.assertFalse(predictor.normalize_coords)
        self.assertFalse(predictor.multimask_output)

    def test_preflight_can_selectively_skip_unannotated_detections(self):
        image_mask = np.zeros((2, 2), dtype=bool)
        annotated = SimpleNamespace(mask=image_mask)
        unannotated = SimpleNamespace(mask=None)
        sample = SimpleNamespace(
            id="sample-a",
            get_field=lambda _: SimpleNamespace(
                detections=[annotated, unannotated]
            ),
        )

        class Dataset:
            def iter_samples(self, progress=False):
                return iter([sample])

        self.assertEqual(
            _preflight_masks(
                Dataset(),
                "detections",
                {},
                skip_unannotated=True,
            ),
            1,
        )
        with self.assertRaisesRegex(ValueError, "1 detections have no"):
            _preflight_masks(Dataset(), "detections", {})


if __name__ == "__main__":
    unittest.main()
