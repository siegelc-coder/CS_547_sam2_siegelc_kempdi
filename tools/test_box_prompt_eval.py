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



if __name__ == "__main__":
    unittest.main()
