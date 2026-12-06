"""Convert image/mask datasets into SAM 2's DAVIS-style PNG training layout."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import os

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

def _create_csv(sample_dir: Path, mask_dir: Path) -> None:
    output_path = 'slake_masks.csv'
    samples = [items for items in sample_dir.iterdir()] 
    masks = [masks for masks in sample_dir.iterdir()]
    index = [i for i in range(len(samples))]
    header=[["sample_id", "detection_index", "mask_path"]]
    
    samples_mask = [list(cluster) for cluster in zip(samples, index, masks)]
    with open(output_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, dialect='excel')
        writer.writerows(header)
        writer.writerows(samples_mask)

def _create_manifest() -> None:
    parser = argparse.ArgumentParser(
        description= "Create a .csv file for processing from the Voxel51/SLAKE dataset"
    )
    parser.add_argument("--slake-id-path", type=Path, help="Input folder containing SLAKE-IDs.")
    parser.add_argument("--slake-mask-path", type=Path, help="Input folder containing SLAKE-Mask-IDs.")
    args = parser.parse_args()
    
    slake_id_path = args.slake_id_path
    slake_mask_path = args.slake_mask_path
    if slake_id_path is None and slake_mask_path is None:    
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError as error:
            parser.error("Tkinter is unavailable. Pass --slake-id-path and --slake-mask-path; ")
        
        root = tk.Tk()
        root.withdraw()
        
        try:
            id_path_name = filedialog.askdirectory(
                title="Select location of SLAKE-ID images.",
                mustexist=True
            )
            
            if not id_path_name:
                parser.exit(0, "Dataset preparation cancelled: no directory selected.\n")
            
            if os.path.exists(id_path_name) and not os.path.isfile(id_path_name):
                if not os.listdir(id_path_name):
                    parser.exit(0, "Dataset preparation cancelled: empty directory.\n")
            
            directory = Path(id_path_name)
            
            for item in directory.iterdir():
                if not item.is_file() or item.suffix.lower() != '.jpg':
                    parser.exit(0, "Dataset preparation cancelled: directory improperly formatted. Ensure all items within the directory are .jpg only.\n")
            
            mask_path_name = filedialog.askdirectory(
                title="Select location of SLAKE-Mask-IDS.",
                mustexist=True
            )
            
            if not mask_path_name:
                parser.exit(0, "Dataset preparation cancelled: no directory selected.\n")
            
            if os.path.exists(mask_path_name) and not os.path.isfile(mask_path_name):
                if not os.listdir(mask_path_name):
                    parser.exit(0, "Dataset preparation canclled: empty directory.\n")
            
            directory = Path(mask_path_name)
            
            for item in directory.iterdir():
                if not item.is_file() or item.suffix.lower() != '.png':
                    parser.exit(0, "Dataset preparation cancelled: directory improperly formatted. Ensure all items within the directory are .png only.\n")
        finally:
            root.destroy()
        sample_dir = Path(id_path_name)
        mask_dir = Path(mask_path_name)
    elif id_path_name is None or mask_path_name is None:
        parser.error("Pass both --slake-id-path and --slake-mask-path, or omit both.")
    
    try:
        _create_csv(sample_dir=sample_dir, mask_dir=mask_dir)
    except ValueError as error:
        parser.error(str(error))    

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


def _save_indexed_png(path: Path, mask: np.ndarray) -> None:
    palette = [channel for value in range(256) for channel in (value, value, value)]
    image = Image.frombytes("P", (mask.shape[1], mask.shape[0]), mask.tobytes())
    image.putpalette(palette)
    image.save(path)


def convert_dataset(manifest: Path, output_dir: Path, source_root: Optional[Path] = None) -> None:
    manifest = manifest.resolve()
    source_root = (source_root or manifest.parent).resolve()
    output_dir = output_dir.resolve()
    grouped = _read_manifest(manifest, source_root)

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    for (split, sequence), frames in sorted(grouped.items()):
        keys = set()
        for rows in frames.values():
            objects = _source_objects(rows)
            if "__indexed_labels__" in objects:
                source_mask = _load_mask(rows[0].mask)
                keys.update(str(int(value)) for value in np.unique(source_mask) if value != 0)
            else:
                keys.update(objects)
        if len(keys) > 255:
            raise ValueError(
                f"Sequence {sequence!r} in split {split!r} has {len(keys)} objects; "
                "SAM 2's indexed PNG format supports at most 255 foreground objects per sequence"
            )
        object_ids = {key: index for index, key in enumerate(sorted(keys), start=1)}

        split_root = output_dir / split
        image_dir = split_root / "JPEGImages" / sequence
        annotation_dir = split_root / "Annotations" / sequence
        image_dir.mkdir(parents=True, exist_ok=True)
        annotation_dir.mkdir(parents=True, exist_ok=True)

        map_path = split_root / "object_id_map.csv"
        map_exists = map_path.exists()
        with map_path.open("a", encoding="utf-8", newline="") as map_stream:
            map_writer = csv.writer(map_stream)
            if not map_exists:
                map_writer.writerow(["sequence", "source_object_id", "sam2_object_id"])
            for source_id, sam2_id in object_ids.items():
                map_writer.writerow([sequence, source_id, sam2_id])

        frame_map_path = split_root / "frame_map.csv"
        frame_map_exists = frame_map_path.exists()
        with frame_map_path.open("a", encoding="utf-8", newline="") as map_stream:
            map_writer = csv.writer(map_stream)
            if not frame_map_exists:
                map_writer.writerow(
                    ["sequence", "source_frame", "sam2_frame", "source_image", "source_mask"]
                )
            for output_frame, (source_frame, rows) in enumerate(sorted(frames.items())):
                output_name = f"{output_frame:05d}"
                with Image.open(rows[0].image) as source_image:
                    rgb_image = source_image.convert("RGB")
                    image_size = rgb_image.size
                    rgb_image.save(image_dir / f"{output_name}.jpg", quality=95)
                mask = _output_mask(rows, object_ids, image_size)
                _save_indexed_png(annotation_dir / f"{output_name}.png", mask)
                map_writer.writerow(
                    [
                        sequence,
                        source_frame,
                        output_frame,
                        rows[0].image,
                        ";".join(str(row.mask) for row in rows),
                    ]
                )

    for split in sorted({current_split for current_split, _ in grouped}):
        split_root = output_dir / split
        sequences = sorted(sequence for current_split, sequence in grouped if current_split == split)
        (split_root / "file_list.txt").write_text(
            "".join(f"{sequence}\n" for sequence in sequences), encoding="utf-8"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert image/mask datasets to SAM 2's DAVIS-style PNG layout."
    )
    parser.add_argument("--manifest", type=Path, help="Input CSV manifest")
    parser.add_argument(
        "--output-dir", type=Path, help="New or empty output directory"
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        help="Base for relative image/mask paths (defaults to the manifest's directory)",
    )
    args = parser.parse_args()

    manifest = args.manifest 
    output_dir = args.output_dir
    if manifest is None and output_dir is None:
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError as error:
            parser.error(
                "Tkinter is unavailable. Pass --manifest and --output-dir; "
                "see tools/README.md for the required CSV format."
            )

        root = tk.Tk()
        root.withdraw()
        try:
            manifest_name = filedialog.askopenfilename(
                title="Select the dataset CSV manifest",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            )
            if not manifest_name:
                parser.exit(0, "Dataset preparation cancelled: no manifest selected.\n")
            output_name = filedialog.askdirectory(
                title="Select a new or empty output directory",
                mustexist=True,
            )
            if not output_name:
                parser.exit(0, "Dataset preparation cancelled: no output folder selected.\n")
        finally:
            root.destroy()
        manifest = Path(manifest_name)
        output_dir = Path(output_name)
    elif manifest is None or output_dir is None:
        parser.error("Pass both --manifest and --output-dir, or omit both to use file dialogs.")
    elif args.source_root is not None and not args.source_root.is_dir():
        parser.error(f"Source root does not exist or is not a directory: {args.source_root}")

    try:
        convert_dataset(manifest, output_dir, args.source_root)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.error(str(error))
    print(f"Converted dataset written to {output_dir.resolve()}")


if __name__ == "__main__":
    main() 
