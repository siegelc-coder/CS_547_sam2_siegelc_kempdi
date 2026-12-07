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

    if not rows:
        raise ValueError(f"No detections found in FiftyOne field {label_field!r}")

    with output_csv.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an annotation template for per-detection mask files."
    )
    parser.add_argument("--dataset", default="Voxel51/SLAKE")
    parser.add_argument("--label-field", default="detections")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument(
        "--output-csv", type=Path, default=Path("experiments/slake_masks.csv")
    )
    parser.add_argument(
        "--mask-dir", type=Path, default=Path("experiments/slake_masks")
    )
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be positive")

    dataset = _load_fiftyone_dataset(args.dataset, args.max_samples)
    count = write_mask_manifest_template(
        dataset, args.output_csv, args.mask_dir, args.label_field
    )
    print(f"Wrote {count} mask annotation rows to {args.output_csv.resolve()}")
    print(f"Save one full-resolution mask per row under {args.mask_dir.resolve()}")
    print("Fill mask_value only when the PNG is an indexed mask.")


if __name__ == "__main__":
    main()
