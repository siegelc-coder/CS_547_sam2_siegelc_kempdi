## SAM 2 toolkits

This directory provides toolkits for additional SAM 2 use cases.

### Preparing a dataset

`prepare_dataset.py` needs an image/mask CSV manifest. Run it from VS Code with
no arguments to choose the manifest and an empty output folder in file dialogs,
or pass paths directly:

```powershell
python tools\prepare_dataset.py --manifest .\my_data\manifest.csv --output-dir .\sam2_dataset
```

The manifest must have `image` and `mask` columns; paths are relative to the
manifest folder by default. Optional columns include `split`, `sequence`,
`frame`, `object_id`, and `mask_value`. The converter outputs SAM 2's
`JPEGImages`/`Annotations` layout. For indexed masks, use one row per frame:

```csv
image,mask,split,sequence,frame
images/00001.jpg,masks/00001.png,train,clip1,1
images/00002.jpg,masks/00002.png,train,clip1,2
```

For separate binary masks per object, use one row per object and frame and add
the same `object_id` across frames for that object. Use `--help` for all CLI
options.

If no manifest has been selected, you will be asked to provide the directory containing the samples
as well as the directory containing the masks, and a manifest will be created for you in your current
directory.

### Box-prompt segmentation evaluation

Install the optional FiftyOne/Hugging Face experiment dependencies with:

```powershell
python -m pip install -e ".[experiments]"
```

`test_sam.py` evaluates official `SAM2ImagePredictor` box prompts against
per-object ground-truth masks in a FiftyOne dataset. It uses each detection's
relative `[x, y, width, height]` box, converts it to pixel `[x1, y1, x2, y2]`,
and writes per-instance IoU to CSV and the dataset-wide instance-mean IoU to
stdout. CUDA inference uses `torch.inference_mode()` and bfloat16 autocast;
other devices run without CUDA autocast.

The evaluator reads masks from `Detection.mask` when present. Otherwise, supply
a CSV with one full-resolution binary or indexed mask per detection:

```csv
sample_id,detection_index,mask_path,mask_value
sample-id-from-fiftyone,0,masks/sample-id-from-fiftyone_0.png,
sample-id-from-fiftyone,1,masks/sample-id-from-fiftyone_1.png,
```

`mask_path` is relative to the mask CSV unless `--mask-root` is given.
`mask_value` is optional; when present, only that positive label value in the
mask is treated as foreground. Run with:

```powershell
python tools\test_sam.py --dataset Voxel51/SLAKE --mask-manifest .\slake_masks.csv --output-csv .\slake_iou.csv
```

The script loads a local FiftyOne dataset if available, otherwise it loads the
identifier from the Hugging Face/FiftyOne Hub. `--max-samples` can limit a
smoke test. The `Voxel51/SLAKE` sample-level `segmentation.mask_path` is a rendered
preview, not a usable ground-truth mask for this evaluator. The original
[SLAKE release](https://huggingface.co/datasets/BoKelvin/SLAKE) includes
semantic masks in `imgs.zip` and a pixel-value map in `mask.txt`. A semantic
mask can be used only when its class matches the detection label; unmatched
detections still need separate annotations.

To create a row for each SLAKE detection, first generate an annotation template:

```powershell
python tools\create_mask_manifest.py --dataset Voxel51/SLAKE --max-samples 5 --output-csv .\experiments\slake_masks.csv --mask-dir .\experiments\slake_masks
```

Create one genuine full-resolution binary or indexed mask at each row's
`mask_path`; the mask must match the dimensions of `image_path`. Use the
`label` and relative bounding-box columns to identify the object. Leave
`mask_value` empty for binary masks; for indexed masks, set it to the positive
object label. `hub_split` and `row_idx` are used when available; `image_path`
provides a stable fallback when Hub data lacks row identifiers. An already-loaded
local dataset is matched by its FiftyOne sample IDs. If the manifest includes
only the detections with genuine masks, pass `--skip-unannotated`; the reported
mean then applies only to annotated detections:

```powershell
python tools\test_sam.py --dataset Voxel51/SLAKE --mask-manifest .\outputs\slake_official\official_masks.csv --max-samples 5 --skip-unannotated --output-csv .\outputs\slake_official\slake_iou.csv
```

Omit `--max-samples` from both commands to prepare and evaluate the full dataset.

### Semi-supervised VOS inference

The `vos_inference.py` script can be used to generate predictions for semi-supervised video object segmentation (VOS) evaluation on datasets such as [DAVIS](https://davischallenge.org/index.html), [MOSE](https://henghuiding.github.io/MOSE/) or the SA-V dataset.

After installing SAM 2 and its dependencies, it can be used as follows ([DAVIS 2017 dataset](https://davischallenge.org/davis2017/code.html) as an example). This script saves the prediction PNG files to the `--output_mask_dir`.
```bash
python ./tools/vos_inference.py \
  --sam2_cfg configs/sam2.1/sam2.1_hiera_b+.yaml \
  --sam2_checkpoint ./checkpoints/sam2.1_hiera_base_plus.pt \
  --base_video_dir /path-to-davis-2017/JPEGImages/480p \
  --input_mask_dir /path-to-davis-2017/Annotations/480p \
  --video_list_file /path-to-davis-2017/ImageSets/2017/val.txt \
  --output_mask_dir ./outputs/davis_2017_pred_pngs
```
(replace `/path-to-davis-2017` with the path to DAVIS 2017 dataset)

To evaluate on the SA-V dataset with per-object PNG files for the object masks, we need to **add the `--per_obj_png_file` flag** as follows (using SA-V val as an example). This script will also save per-object PNG files for the output masks under the `--per_obj_png_file` flag.
```bash
python ./tools/vos_inference.py \
  --sam2_cfg configs/sam2.1/sam2.1_hiera_b+.yaml \
  --sam2_checkpoint ./checkpoints/sam2.1_hiera_base_plus.pt \
  --base_video_dir /path-to-sav-val/JPEGImages_24fps \
  --input_mask_dir /path-to-sav-val/Annotations_6fps \
  --video_list_file /path-to-sav-val/sav_val.txt \
  --per_obj_png_file \
  --output_mask_dir ./outputs/sav_val_pred_pngs
```
(replace `/path-to-sav-val` with the path to SA-V val)

Then, we can use the evaluation tools or servers for each dataset to get the performance of the prediction PNG files above.

Note: by default, the `vos_inference.py` script above assumes that all objects to track already appear on frame 0 in each video (as is the case in DAVIS, MOSE or SA-V). **For VOS datasets that don't have all objects to track appearing in the first frame (such as LVOS or YouTube-VOS), please add the `--track_object_appearing_later_in_video` flag when using `vos_inference.py`**.


slight comment here just so i can commit
