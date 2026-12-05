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


def _as_binary_mask(
    mask: np.ndarray, expected_shape: Tuple[int, int], description: str
) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask[..., 0]
    if mask.ndim == 3 and mask.shape[-1] in (3, 4):
        if not np.all(mask[..., :3] == mask[..., :1]):
            raise ValueError(f"{description} is color-coded; supply a grayscale/indexed mask")
        mask = mask[..., 0]
    if mask.ndim != 2 or mask.shape != expected_shape:
        raise ValueError(
            f"{description} must have full image dimensions {expected_shape}; got {mask.shape}"
        )
    if not np.issubdtype(mask.dtype, np.number) and mask.dtype != np.bool_:
        raise ValueError(f"{description} must contain numeric mask values")
    if not np.all(np.isfinite(mask)):
        raise ValueError(f"{description} contains non-finite values")
    binary_mask = mask > 0
    if not np.any(binary_mask):
        raise ValueError(f"{description} is empty")
    return binary_mask


def read_mask_manifest(
    manifest_path: Path, mask_root: Optional[Path] = None
) -> Dict[Tuple[str, int], Tuple[Path, Optional[int]]]:
    """Read per-instance masks keyed by FiftyOne sample ID and detection index."""
    manifest_path = manifest_path.resolve()
    root = (mask_root or manifest_path.parent).resolve()
    masks: Dict[Tuple[str, int], Tuple[Path, Optional[int]]] = {}
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "detection_index", "mask_path"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                "Mask manifest must contain sample_id, detection_index, and mask_path columns"
            )
        for line, row in enumerate(reader, start=2):
            sample_id = (row.get("sample_id") or "").strip()
            path_value = (row.get("mask_path") or "").strip()
            try:
                detection_index = int(row.get("detection_index") or "")
                raw_mask_value = (row.get("mask_value") or "").strip()
                mask_value = int(raw_mask_value) if raw_mask_value else None
            except ValueError as error:
                raise ValueError(
                    f"Mask manifest line {line}: detection_index and mask_value must be integers"
                ) from error
            if mask_value is not None and mask_value <= 0:
                raise ValueError(f"Mask manifest line {line}: mask_value must be positive")
            if not sample_id or not path_value or detection_index < 0:
                raise ValueError(
                    f"Mask manifest line {line}: sample_id, mask_path, and a non-negative "
                    "detection_index are required"
                )
            path = (root / path_value).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Mask manifest line {line}: mask not found: {path}")
            key = (sample_id, detection_index)
            if key in masks:
                raise ValueError(
                    f"Mask manifest line {line}: duplicate mask for {sample_id}, "
                    f"detection {detection_index}"
                )
            masks[key] = (path, mask_value)
    return masks


def _get_detections(sample, label_field: str):
    labels = sample.get_field(label_field)
    if labels is None:
        return []
    detections = getattr(labels, "detections", None)
    if detections is None:
        raise TypeError(
            f"FiftyOne field {label_field!r} must contain Detections, "
            f"not {type(labels).__name__}"
        )
    return detections


def _load_fiftyone_dataset(name: str, max_samples: Optional[int]):
    try:
        import fiftyone as fo
        from fiftyone.utils.huggingface import load_from_hub
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "FiftyOne is required for dataset experiments. "
            'Install it with `python -m pip install -e ".[experiments]"`.'
        ) from error

    if name in fo.list_datasets():
        dataset = fo.load_dataset(name)
        return dataset.limit(max_samples) if max_samples is not None else dataset
    return load_from_hub(name, max_samples=max_samples, persistent=False)

if __name__ == "__main__":
    main()