"""Load datasets and per-instance mask manifests for CS 547 experiments."""

from pathlib import Path
from typing import Optional

try:
    from tools.test_sam import _load_fiftyone_dataset, read_mask_manifest
except ModuleNotFoundError:
    from tools.test_sam import _load_fiftyone_dataset, read_mask_manifest


def load_experiment_dataset(name: str, max_samples: Optional[int] = None):
    """Load a local FiftyOne dataset or download a Hugging Face Hub dataset."""
    return _load_fiftyone_dataset(name, max_samples)


def load_external_masks(manifest: Path, mask_root: Optional[Path] = None):
    """Load a CSV manifest keyed by FiftyOne sample ID and detection index."""
    return read_mask_manifest(manifest, mask_root)