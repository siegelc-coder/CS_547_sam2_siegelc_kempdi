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
    from test_sam import _preflight_masks, run_dataset_experiment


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

if __name__ == "__main__":
    main()
