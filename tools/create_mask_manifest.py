"""Create a CSV template for external per-instance ground-truth masks."""

import argparse
import csv
import os
from pathlib import Path

try:
    from test_sam import _get_detections, _load_fiftyone_dataset
except ModuleNotFoundError as error:
    if error.name != "test_sam":
        raise
    from tools.test_sam import _get_detections, _load_fiftyone_dataset


if __name__ == "__main__":
    main()
