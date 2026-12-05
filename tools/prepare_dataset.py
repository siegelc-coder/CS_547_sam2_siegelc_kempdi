"""Convert image/mask datasets into SAM 2's DAVIS-style PNG training layout."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ManifestRow:
    line: int
    split: str
    sequence: str
    frame: int
    image: Path
    mask: Path
    object_id: Optional[str]
    mask_value: Optional[int]


def _safe_name(value: str, field: str, line: int) -> str:
    value = value.strip()
    if not value or value in {".", ".."} or Path(value).name != value:
        raise ValueError(f"Manifest line {line}: {field} must be a non-empty name, not a path")
    return value


def _read_manifest(manifest: Path, source_root: Path) -> Dict[Tuple[str, str], Dict[int, List[ManifestRow]]]:
    grouped: Dict[Tuple[str, str], Dict[int, List[ManifestRow]]] = {}
    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"image", "mask"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Manifest must have at least 'image' and 'mask' columns")

        for line, raw in enumerate(reader, start=2):
            image_value = (raw.get("image") or "").strip()
            mask_value_path = (raw.get("mask") or "").strip()
            if not image_value or not mask_value_path:
                raise ValueError(f"Manifest line {line}: image and mask are required")

            image_path = (source_root / image_value).resolve()
            mask_path = (source_root / mask_value_path).resolve()
            if not image_path.is_file():
                raise FileNotFoundError(f"Manifest line {line}: image not found: {image_path}")
            if not mask_path.is_file():
                raise FileNotFoundError(f"Manifest line {line}: mask not found: {mask_path}")

            split = _safe_name(raw.get("split") or "train", "split", line)
            sequence = _safe_name(
                raw.get("sequence") or image_path.stem, "sequence", line
            )
            frame_value = (raw.get("frame") or "0").strip()
            try:
                frame = int(frame_value)
            except ValueError as error:
                raise ValueError(
                    f"Manifest line {line}: frame must be a non-negative integer"
                ) from error
            if frame < 0:
                raise ValueError(f"Manifest line {line}: frame must be non-negative")

            object_id = (raw.get("object_id") or "").strip() or None
            raw_mask_value = (raw.get("mask_value") or "").strip()
            try:
                selected_value = int(raw_mask_value) if raw_mask_value else None
            except ValueError as error:
                raise ValueError(
                    f"Manifest line {line}: mask_value must be an integer"
                ) from error
            if selected_value is not None and selected_value <= 0:
                raise ValueError(
                    f"Manifest line {line}: mask_value must be positive"
                )

            row = ManifestRow(
                line=line,
                split=split,
                sequence=sequence,
                frame=frame,
                image=image_path,
                mask=mask_path,
                object_id=object_id,
                mask_value=selected_value,
            )
            frames = grouped.setdefault((split, sequence), {})
            frames.setdefault(frame, []).append(row)

    if not grouped:
        raise ValueError("Manifest contains no data rows")

    for (split, sequence), frames in grouped.items():
        for frame, rows in frames.items():
            images = {row.image for row in rows}
            if len(images) != 1:
                raise ValueError(
                    f"Sequence {sequence!r}, frame {frame}: rows refer to different images"
                )
            per_object_modes = {row.object_id is not None or row.mask_value is not None for row in rows}
            if len(per_object_modes) != 1:
                raise ValueError(
                    f"Sequence {sequence!r}, frame {frame}: do not mix indexed label maps "
                    "and per-object mask rows"
                )
            if per_object_modes == {False} and len(rows) != 1:
                raise ValueError(
                    f"Sequence {sequence!r}, frame {frame}: indexed label maps need one row"
                )
    return grouped


def _load_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        values = np.asarray(image)
    if values.ndim == 3:
        if values.shape[2] not in (3, 4) or not np.all(values[..., :3] == values[..., :1]):
            raise ValueError(
                f"Mask {path} is color-coded; convert it to an indexed/grayscale mask first"
            )
        values = values[..., 0]
    if values.ndim != 2 or not (
        np.issubdtype(values.dtype, np.integer) or np.issubdtype(values.dtype, np.bool_)
    ):
        raise ValueError(f"Mask {path} must be a 2D integer or binary image")
    return values


def _source_objects(rows: List[ManifestRow]) -> Dict[str, List[Tuple[ManifestRow, Optional[int]]]]:
    """Return source object keys mapped to masks (None means use all labels in the mask)."""
    objects: Dict[str, List[Tuple[ManifestRow, Optional[int]]]] = {}
    if rows[0].object_id is None and rows[0].mask_value is None:
        objects["__indexed_labels__"] = [(rows[0], None)]
        return objects

    for row in rows:
        if row.object_id is not None:
            key = row.object_id
        elif row.mask_value is not None:
            key = str(row.mask_value)
        else:
            raise ValueError(f"Manifest line {row.line}: invalid mixed mask rows")
        objects.setdefault(key, []).append((row, row.mask_value))
    return objects


def _output_mask(
    rows: List[ManifestRow], object_ids: Dict[str, int], image_size: Tuple[int, int]
) -> np.ndarray:
    width, height = image_size
    combined = np.zeros((height, width), dtype=np.uint8)
    indexed_labels = rows[0].object_id is None and rows[0].mask_value is None

    if indexed_labels:
        values = _load_mask(rows[0].mask)
        if values.shape != (height, width):
            raise ValueError(f"Mask dimensions do not match image: {rows[0].mask}")
        for value in np.unique(values):
            if value == 0:
                continue
            source_key = str(int(value))
            if source_key not in object_ids:
                raise ValueError(f"No output ID assigned for label {source_key}")
            combined[values == value] = object_ids[source_key]
        return combined

    for row in rows:
        values = _load_mask(row.mask)
        if values.shape != (height, width):
            raise ValueError(f"Mask dimensions do not match image: {row.mask}")
        selected = values == row.mask_value if row.mask_value is not None else values > 0
        key = row.object_id if row.object_id is not None else str(row.mask_value)
        output_id = object_ids[key]
        occupied = (combined != 0) & selected & (combined != output_id)
        if np.any(occupied):
            raise ValueError(
                f"Overlapping masks for different objects in sequence {row.sequence!r}, "
                f"frame {row.frame}"
            )
        combined[selected] = output_id
    return combined




if __name__ == "__main__":
    main()
