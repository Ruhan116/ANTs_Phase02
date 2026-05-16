# ANTs — YOLOv12 (VisDrone) Experiments

This repo contains a set of notebooks used to train and evaluate **YOLOv12X** on the **VisDrone2019-DET** dataset, compare **Version 1 (V1)** vs **Version 2 (V2)** model variants, and run **multi-object tracking** (ByteTrack) on a VisDrone-MOT scene.

The notebooks are written primarily for **Kaggle** (they use `/kaggle/input` and `/kaggle/working` paths), but the logic can be adapted to local runs.

## Experiment results (from saved notebook outputs)

All outputs (tables, plots, logs, and rendered media) are contained in the `.ipynb` notebooks.

### Training (Ultralytics validation during training)

Metrics below are the final validation summary printed at the end of training (VisDrone DET val: 548 images / 38,759 instances).

| Experiment | imgsz | batch | epochs | runtime | Val P | Val R | Val mAP50 | Val mAP50-95 | Speed (inf ms/img) | Best weights |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| V1 (`version_1/yolov12.ipynb`) | 640 | 8 | 8 | 3.402 h | 0.578 | 0.453 | 0.458 | 0.264 | 12.1 | `/kaggle/working/runs/train/yolo12x_visdrone/weights/best.pt` |
| V2 (`version_2/yolo12-v2.ipynb`) | 1024 | 4 | 8 | 10.570 h | 0.647 | 0.552 | 0.572 | 0.345 | 34.1 | `/kaggle/working/runs/train/yolo12x_visdrone/weights/best.pt` |

### Custom evaluation (AP@0.5, human + car only)

These numbers are printed by the **custom AP@0.5 evaluator** in the version notebooks (the block table that looks like `Class / AP@0.5 / Bar`). This is **not** the same as Ultralytics COCO-style `model.val()` and can differ due to prediction collection + matching details.

| Experiment | Human AP@0.5 | Car AP@0.5 | mAP@0.5 (human+car) |
|---|---:|---:|---:|
| V1 (`version_1/yolov12.ipynb`) | 0.3704 | 0.7925 | 0.5814 |
| V2 (`version_2/yolo12-v2.ipynb`) | 0.4416 | 0.8064 | 0.6240 |

V1 note: the notebook also reports the underlying split as `pedestrian AP@0.5 = 0.3972` and `people AP@0.5 = 0.1832`, with `human (combined) = 0.3704`.

### Model comparison (Human + Car task)

The following **task metrics** come from `model_comparison.ipynb` (Human + Car only, AP@0.5), where:
- V1 “human” is computed as the mean of `pedestrian` and `people`.
- V2 “human” is the merged `human` class.

| Metric | V1 | V2 | Δ (V2−V1) |
|---|---:|---:|---:|
| Human AP@0.5 | 0.2457 | 0.4437 | +0.1980 |
| Car AP@0.5 | 0.7762 | 0.8381 | +0.0619 |
| Task mAP@0.5 (human+car) | 0.5110 | 0.6409 | +0.1299 |
| Precision | 0.6250 | 0.6984 | +0.0734 |
| Recall | 0.5152 | 0.6341 | +0.1189 |
| F1 | 0.5648 | 0.6647 | +0.0999 |

Latency/throughput (from the same comparison run):
- V1 @ 640px: pre 0.5ms, inf 50.7ms, post 1.2ms → ~19.1 FPS
- V2 @ 1024px: pre 1.3ms, inf 144.8ms, post 1.4ms → ~6.8 FPS

## What’s in here

### Notebooks

- `version_1/yolov12.ipynb`
  - V1 training/evaluation pipeline.
  - Uses the original **VisDrone 10-class** label schema.
  - Typical training resolution: **640**.
  - Uses tiled inference utilities (SAHI-style) for small-object robustness.

- `version_2/yolo12-v2.ipynb`
  - V2 training/evaluation pipeline.
  - Remaps VisDrone **10 classes → 9 classes** by merging:
    - `pedestrian` + `people` → `human`.
  - Typical training resolution: **1024** (larger input for tiny objects).

- `data-exploration.ipynb`
  - Dataset EDA for VisDrone training labels:
    - class distribution
    - bounding-box area / aspect ratio distributions
    - spatial distribution
  - Key takeaway: VisDrone contains a high fraction of **tiny objects**, motivating higher resolution and/or tiled inference.

- `model_comparison.ipynb`
  - Side-by-side comparison of V1 vs V2 on **VisDrone2019-DET-test-dev**.
  - Runs:
    1) **Canonical** Ultralytics evaluation via `model.val()`.
    2) A **custom evaluation pipeline** (pred collection + TP/FP matching) to support:
       - unified task metrics (e.g., `human` + `car`)
       - PR curves and confidence sweeps (max-F1)
       - size-stratified AP across scale bands (`tiny/small/medium/large`)
       - richer qualitative debugging

- `object_tracking.ipynb`
  - Loads a trained YOLOv12 model (currently configured for **V2** weights).
  - Downloads a scene from the HuggingFace dataset **Voxel51/visdrone-mot**.
  - Runs **ByteTrack** via `model.track(..., tracker="bytetrack.yaml", persist=True)`.
  - Renders an annotated MP4 inline (Kaggle-friendly).

### Other

- `Phase 2 - Technical Assessment (AI_ML) - Antlings Internship v2.2.pdf`
  - Project/assessment document.

## Datasets and paths (Kaggle)

Most notebooks assume the following Kaggle inputs:

- VisDrone DET dataset:
  - `DATASET_ROOT = /kaggle/input/datasets/banuprasadb/visdrone-dataset/VisDrone_Dataset`
  - Expected subfolders:
    - `VisDrone2019-DET-train/images`, `VisDrone2019-DET-train/labels`
    - `VisDrone2019-DET-val/images`, `VisDrone2019-DET-val/labels`
    - `VisDrone2019-DET-test-dev/images`, `VisDrone2019-DET-test-dev/labels`

- Trained weights (used by `model_comparison.ipynb` and `object_tracking.ipynb`):
  - V1: `capablemann/yolov12-v1-trained-visdrone`
  - V2: `ahmedshafinruhan/yolo12-v2-visdrone-trained`

If you fork these notebooks, you’ll likely only need to update the dataset/weights root paths.

## Label schemas

### V1 schema (10 classes)

```
0 pedestrian
1 people
2 bicycle
3 car
4 van
5 truck
6 tricycle
7 awning-tricycle
8 bus
9 motor
```

### V2 schema (9 classes)

V2 merges class 0 and 1 into a single `human` class, then shifts indices:

```
0 human
1 bicycle
2 car
3 van
4 truck
5 tricycle
6 awning-tricycle
7 bus
8 motor
```

The V2 notebook defines a remap dictionary to transform original VisDrone labels into the 9-class format.

## Why `model.val()` and the custom evaluation both exist

- Use **`model.val()`** when you need **canonical** Ultralytics metrics and direct comparability.
- Use the **custom pipeline** when you need analysis that `val()` does not directly expose:
  - confidence sweeps (max-F1)
  - task-specific aggregation/remapping (e.g., V1 two human classes)
  - size-stratified AP (tiny/small/medium/large)
  - saving raw per-image predictions for debugging and downstream pipelines (e.g., tracking)

If AP values differ between the two, it is typically due to differences in:
- NMS/IoU settings used during prediction vs evaluation
- confidence thresholding
- matching logic (greedy TP/FP rules)
- tiled vs full-frame inference

## Object tracking notes

`object_tracking.ipynb` is a demo pipeline:

1. Load YOLO weights (currently V2).
2. Download frames for one VisDrone-MOT scene.
3. Run ByteTrack (`persist=True`) across frames.
4. Render an annotated video.

Important knobs:
- `imgsz`: tracking inference resolution (the notebook currently uses `imgsz=640` in tracking even though V2 is trained at higher resolution; increasing it can help tiny objects but costs speed).
- `conf`/`iou`: detector thresholds and NMS IoU during tracking.
- `MAX_FRAMES`: limits runtime and output size.

## Reproducing results (recommended: Kaggle)

1. Add VisDrone dataset and the trained weights datasets as Kaggle inputs.
2. Open and run the notebooks in order:
   - `data-exploration.ipynb`
   - `version_1/yolov12.ipynb` and/or `version_2/yolo12-v2.ipynb`
   - `model_comparison.ipynb`
   - `object_tracking.ipynb`

## Local usage (Windows/Linux)

These notebooks assume Kaggle paths; for local usage you’ll need to:

- Replace `/kaggle/input/...` with your local dataset/weights directories.
- Install dependencies (typical):

```bash
pip install ultralytics opencv-python numpy matplotlib seaborn pyyaml albumentations supervision huggingface_hub
```

You’ll also need `ffmpeg` available on PATH if you want to re-encode videos in `object_tracking.ipynb`.

## Quick glossary

- **Tiled inference (SAHI-style)**: split a high-res image into overlapping tiles, run detection per tile, then merge via NMS. Useful for tiny objects.
- **Scale-band stratification**: compute metrics separately for objects grouped by normalized area (e.g., `tiny < 0.001`) to reveal resolution limits.
- **ByteTrack**: a multi-object tracking method that links detections over time; robust in crowded scenes.

