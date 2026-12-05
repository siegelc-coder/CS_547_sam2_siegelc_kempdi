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


if __name__ == "__main__":
    unittest.main()
