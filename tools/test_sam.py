"""Evaluate SAM 2 box prompts against per-instance masks in a FiftyOne dataset."""

import argparse
import csv
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image


def relative_box_to_xyxy(
    box: Tuple[float, float, float, float], image_width: int, image_height: int
) -> np.ndarray:
    """Convert FiftyOne's relative [x, y, width, height] box to pixel XYXY."""
    if len(box) != 4 or image_width <= 0 or image_height <= 0:
        raise ValueError("A box needs four values and the image dimensions must be positive")
    x, y, width, height = (float(value) for value in box)
    if not all(math.isfinite(value) for value in (x, y, width, height)):
        raise ValueError(f"Box values must be finite: {box}")
    if x < 0 or y < 0 or width <= 0 or height <= 0 or x >= 1 or y >= 1:
        raise ValueError(f"Invalid relative [x, y, width, height] box: {box}")
    if x + width > 1.00001 or y + height > 1.00001:
        raise ValueError(f"Relative box extends beyond the image: {box}")

    x1 = x * image_width
    y1 = y * image_height
    x2 = min((x + width) * image_width, float(image_width))
    y2 = min((y + height) * image_height, float(image_height))
    return np.asarray([x1, y1, x2, y2], dtype=np.float32)


def binary_iou(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=bool)
    ground_truth = np.asarray(ground_truth, dtype=bool)
    if prediction.shape != ground_truth.shape:
        raise ValueError(
            f"Prediction and ground-truth mask sizes differ: "
            f"{prediction.shape} != {ground_truth.shape}"
        )
    intersection = np.count_nonzero(prediction & ground_truth)
    union = np.count_nonzero(prediction | ground_truth)
    if union == 0:
        raise ValueError("Cannot compute IoU for two empty masks")
    return float(intersection / union)

if __name__ == "__main__":
    main()