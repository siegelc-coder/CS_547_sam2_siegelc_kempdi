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


if __name__ == "__main__":
    unittest.main()
