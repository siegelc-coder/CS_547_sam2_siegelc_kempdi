"""Evaluate SAM 2 box prompts against per-instance masks in a FiftyOne dataset."""

import argparse
import csv
import math
import os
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
    """Read per-instance masks keyed by sample ID or Hub row and detection index."""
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
            row_idx = (row.get("row_idx") or "").strip()
            hub_split = (row.get("hub_split") or "").strip()
            image_path = (row.get("image_path") or "").strip()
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
            if (
                (not sample_id and not row_idx and not image_path)
                or bool(row_idx) != bool(hub_split)
                or not path_value
                or detection_index < 0
            ):
                raise ValueError(
                    f"Mask manifest line {line}: provide sample_id or both row_idx and "
                    "hub_split, plus mask_path and a non-negative detection_index"
                )
            path = (root / path_value).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Mask manifest line {line}: mask not found: {path}")
            keys = []
            if sample_id:
                keys.append((sample_id, detection_index))
            if row_idx:
                keys.append((f"hub-row:{hub_split}:{row_idx}", detection_index))
            if image_path:
                keys.append((_image_path_key(image_path), detection_index))
            if any(key in masks for key in keys):
                raise ValueError(
                    f"Mask manifest line {line}: duplicate mask for {sample_id}, "
                    f"detection {detection_index}"
                )
            for key in keys:
                masks[key] = (path, mask_value)
    return masks


def _hub_row_key(sample) -> Optional[str]:
    row_idx = getattr(sample, "row_idx", None)
    tags = getattr(sample, "tags", None) or []
    if row_idx is None or not tags:
        return None
    return f"hub-row:{tags[0]}:{row_idx}"


def _image_path_key(image_path: str) -> str:
    normalized_path = os.path.normcase(os.path.abspath(image_path))
    return f"image-path:{normalized_path}"


def _sample_image_key(sample) -> Optional[str]:
    image_path = getattr(sample, "filepath", None)
    if not image_path:
        return None
    return _image_path_key(image_path)


def _has_manifest_mask(sample, detection_index: int, mask_manifest) -> bool:
    if (sample.id, detection_index) in mask_manifest:
        return True
    row_key = _hub_row_key(sample)
    if row_key is not None and (row_key, detection_index) in mask_manifest:
        return True
    image_key = _sample_image_key(sample)
    return image_key is not None and (image_key, detection_index) in mask_manifest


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


def _preflight_masks(
    dataset, label_field: str, mask_manifest, skip_unannotated: bool = False
) -> int:
    instance_count = 0
    annotated_count = 0
    missing = []
    for sample in dataset.iter_samples(progress=False):
        for index, detection in enumerate(_get_detections(sample, label_field)):
            instance_count += 1
            if detection.mask is not None or _has_manifest_mask(
                sample, index, mask_manifest
            ):
                annotated_count += 1
            else:
                missing.append((sample.id, index))
    if missing and not skip_unannotated:
        examples = ", ".join(
            f"({sample_id}, {index})" for sample_id, index in missing[:5]
        )
        raise ValueError(
            f"{len(missing)} detections have no per-object ground-truth mask "
            f"in field {label_field!r} or the mask manifest. Examples: {examples}. "
            "Provide binary/indexed full-image masks via --mask-manifest; bounding boxes "
            "or rendered segmentation previews are not ground-truth masks."
        )
    if instance_count == 0:
        raise ValueError(f"FiftyOne field {label_field!r} contains no detections")
    if annotated_count == 0:
        raise ValueError("No detections have ground-truth masks to evaluate")
    return annotated_count


def _ground_truth_mask(
    detection,
    sample_id: str,
    detection_index: int,
    mask_manifest: Dict[Tuple[str, int], Tuple[Path, Optional[int]]],
    expected_shape: Tuple[int, int],
    row_key: Optional[str] = None,
    image_key: Optional[str] = None,
) -> np.ndarray:
    description = f"Ground-truth mask for sample {sample_id}, detection {detection_index}"
    if detection.mask is not None:
        return _as_binary_mask(detection.mask, expected_shape, description)

    keys = [(sample_id, detection_index)]
    if row_key is not None:
        keys.append((row_key, detection_index))
    if image_key is not None:
        keys.append((image_key, detection_index))
    key = next(key for key in keys if key in mask_manifest)
    mask_path, mask_value = mask_manifest[key]
    with Image.open(mask_path) as image:
        mask = np.asarray(image)
    if mask.ndim == 3 and mask.shape[-1] in (3, 4):
        if not np.all(mask[..., :3] == mask[..., :1]):
            raise ValueError(
                f"Mask {mask_path} is color-coded; provide grayscale/indexed masks"
            )
        mask = mask[..., 0]
    if mask.ndim != 2 or mask.shape != expected_shape:
        raise ValueError(
            f"Mask {mask_path} must have full image dimensions {expected_shape}; "
            f"got {mask.shape}"
        )
    binary = mask == mask_value if mask_value is not None else mask > 0
    if not np.any(binary):
        raise ValueError(f"{description} is empty in {mask_path}")
    return binary


def evaluate_dataset(
    dataset,
    predictor,
    device: torch.device,
    label_field: str,
    mask_manifest: Dict[Tuple[str, int], Tuple[Path, Optional[int]]],
    skip_unannotated: bool = False,
) -> list:
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    rows = []
    with torch.inference_mode(), autocast:
        for sample in dataset.iter_samples(progress=True):
            with Image.open(sample.filepath) as source_image:
                image = source_image.convert("RGB")
                image_array = np.asarray(image)
                height, width = image_array.shape[:2]

            detections = list(enumerate(_get_detections(sample, label_field)))
            if skip_unannotated:
                detections = [
                    (index, detection)
                    for index, detection in detections
                    if detection.mask is not None
                    or _has_manifest_mask(sample, index, mask_manifest)
                ]
            if not detections:
                continue
            predictor.set_image(image_array)
            for index, detection in detections:
                box = relative_box_to_xyxy(detection.bounding_box, width, height)
                ground_truth = _ground_truth_mask(
                    detection,
                    sample.id,
                    index,
                    mask_manifest,
                    (height, width),
                    _hub_row_key(sample),
                    _sample_image_key(sample),
                )
                masks, _, _ = predictor.predict(
                    box=box,
                    multimask_output=False,
                    normalize_coords=False,
                )
                iou = binary_iou(masks[0], ground_truth)
                rows.append(
                    {
                        "sample_id": sample.id,
                        "detection_index": index,
                        "label": detection.label or "",
                        "x1": float(box[0]),
                        "y1": float(box[1]),
                        "x2": float(box[2]),
                        "y2": float(box[3]),
                        "iou": iou,
                    }
                )
    if not rows:
        raise ValueError("No mask predictions were evaluated")
    return rows


def run_dataset_experiment(
    dataset,
    device: torch.device,
    label_field: str,
    mask_manifest: Dict[Tuple[str, int], Tuple[Path, Optional[int]]],
    sam2_config: str,
    checkpoint: Path,
    skip_unannotated: bool = False,
) -> list:
    """Build SAM 2, run box-prompt inference, and return per-instance IoU rows."""
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model = build_sam2(sam2_config, str(checkpoint), device=device)
    predictor = SAM2ImagePredictor(model)
    return evaluate_dataset(
        dataset,
        predictor,
        device,
        label_field,
        mask_manifest,
        skip_unannotated,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate SAM 2 box prompts using per-instance mask IoU."
    )
    parser.add_argument(
        "--dataset",
        default="Voxel51/SLAKE",
        help="Local FiftyOne dataset name or Hugging Face/FiftyOne Hub identifier",
    )
    parser.add_argument("--label-field", default="detections")
    parser.add_argument(
        "--mask-manifest",
        type=Path,
        help="CSV with sample_id,detection_index,mask_path[,mask_value] for missing masks",
    )
    parser.add_argument(
        "--mask-root",
        type=Path,
        help="Base directory for relative mask paths (defaults to the mask CSV directory)",
    )
    parser.add_argument("--max-samples", type=int)
    parser.add_argument(
        "--skip-unannotated",
        action="store_true",
        help="Evaluate only detections with a ground-truth mask in the field or manifest",
    )
    parser.add_argument(
        "--sam2-config", default="configs/sam2.1/sam2.1_hiera_t.yaml"
    )
    parser.add_argument(
        "--checkpoint", default="checkpoints/sam2.1_hiera_tiny.pt"
    )
    parser.add_argument("--output-csv", type=Path, default=Path("box_prompt_iou.csv"))
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be positive")

    mask_manifest = (
        read_mask_manifest(args.mask_manifest, args.mask_root)
        if args.mask_manifest
        else {}
    )
    dataset = _load_fiftyone_dataset(args.dataset, args.max_samples)
    instance_count = _preflight_masks(
        dataset,
        args.label_field,
        mask_manifest,
        skip_unannotated=args.skip_unannotated,
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA is available, but this GPU does not support bfloat16 autocast")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Evaluating {instance_count} annotated instances on {device}")

    rows = run_dataset_experiment(
        dataset,
        device,
        args.label_field,
        mask_manifest,
        args.sam2_config,
        args.checkpoint,
        skip_unannotated=args.skip_unannotated,
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    mean_iou = float(np.mean([row["iou"] for row in rows]))
    print(
        f"Evaluated {len(rows)} annotated instances; mean IoU: {mean_iou:.6f}"
    )
    print(f"Per-instance results: {args.output_csv.resolve()}")


if __name__ == "__main__":
    main()