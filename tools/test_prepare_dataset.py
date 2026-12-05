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

if __name__ == "__main__":
    unittest.main()
