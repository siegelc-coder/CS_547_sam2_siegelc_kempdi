"""Run the CS 547 SAM 2 box-prompt experiments."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from kempdi_siegelc_dataset_loader import (
    load_experiment_dataset,
    load_external_masks,
)

try:
    from tools.test_sam import _preflight_masks, run_dataset_experiment
except ModuleNotFoundError:
    from tools.test_sam import _preflight_masks, run_dataset_experiment


def device_helper():
    if torch.cuda.is_available():
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "CUDA is available, but this GPU does not support bfloat16 autocast"
            )
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def dataset_helper(dataset_name: str, max_samples=None):
    """Load a local FiftyOne dataset or a dataset from its Hub identifier."""
    return load_experiment_dataset(dataset_name, max_samples)


def test_dataset(
    dataset,
    device: torch.device,
    label_field: str,
    mask_manifest,
    sam2_config: str,
    checkpoint: Path,
):
    """Run SAM 2 box prompts and return per-instance IoU results."""
    return run_dataset_experiment(
        dataset,
        device,
        label_field,
        mask_manifest,
        sam2_config,
        checkpoint,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a SAM 2 box-prompt experiment on a FiftyOne dataset."
    )
    parser.add_argument(
        "--experiment",
        choices=("original", "new-dataset"),
        required=True,
        help="Label for the experiment in the output",
    )
    parser.add_argument("--dataset", default="Voxel51/SLAKE")
    parser.add_argument("--label-field", default="detections")
    parser.add_argument("--mask-manifest", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument(
        "--sam2-config", default="configs/sam2.1/sam2.1_hiera_t.yaml"
    )
    parser.add_argument(
        "--checkpoint", default="checkpoints/sam2.1_hiera_tiny.pt"
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("experiments/box_prompt_iou.csv"),
    )
    args = parser.parse_args()

    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be positive")
    if not Path(args.checkpoint).is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    mask_manifest = load_external_masks(args.mask_manifest, args.mask_root)
    dataset = dataset_helper(args.dataset, args.max_samples)
    instance_count = _preflight_masks(dataset, args.label_field, mask_manifest)
    device = device_helper()
    print(
        f"Experiment: {args.experiment}; "
        f"dataset: {args.dataset}; instances: {instance_count}; device: {device}"
    )

    rows = test_dataset(
        dataset,
        device,
        args.label_field,
        mask_manifest,
        args.sam2_config,
        args.checkpoint,
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["experiment", "dataset", *list(rows[0])],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {"experiment": args.experiment, "dataset": args.dataset, **row}
            )

    mean_iou = float(np.mean([row["iou"] for row in rows]))
    print(
        f"Evaluated {len(rows)} instances; "
        f"{args.experiment} mean IoU: {mean_iou:.6f}"
    )
    print(f"Per-instance results: {args.output_csv.resolve()}")


if __name__ == "__main__":
    main()