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


def write_mask_manifest_template(
    dataset,
    output_csv: Path,
    mask_dir: Path,
    label_field: str = "detections",
) -> int:
    """Write one annotation row per detection and return the row count."""
    output_csv = output_csv.resolve()
    mask_dir = mask_dir.resolve()
    if output_csv.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing annotation template: {output_csv}"
        )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    fields = [
        "sample_id",
        "detection_index",
        "mask_path",
        "mask_value",
        "hub_split",
        "row_idx",
        "image_path",
        "label",
        "bbox_x",
        "bbox_y",
        "bbox_width",
        "bbox_height",
    ]
    rows = []
    for sample_index, sample in enumerate(dataset.iter_samples(progress=False)):
        raw_row_idx = getattr(sample, "row_idx", None)
        row_idx = "" if raw_row_idx is None else str(raw_row_idx)
        hub_split = (getattr(sample, "tags", None) or [""])[0] if row_idx else ""
        for detection_index, detection in enumerate(
            _get_detections(sample, label_field)
        ):
            mask_path = mask_dir / (
                f"sample_{sample_index:06d}_detection_{detection_index:03d}.png"
            )
            relative_mask_path = Path(
                os.path.relpath(mask_path, output_csv.parent)
            ).as_posix()
            x, y, width, height = detection.bounding_box
            rows.append(
                {
                    "sample_id": sample.id,
                    "detection_index": detection_index,
                    "mask_path": relative_mask_path,
                    "mask_value": "",
                    "hub_split": hub_split if row_idx != "" else "",
                    "row_idx": row_idx,
                    "image_path": str(Path(sample.filepath).resolve()),
                    "label": detection.label or "",
                    "bbox_x": x,
                    "bbox_y": y,
                    "bbox_width": width,
                    "bbox_height": height,
                }
            )

if __name__ == "__main__":
    main()
