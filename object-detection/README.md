# Drone vehicle OBB benchmark

Compare **YOLO26s-OBB, YOLO11s-OBB, and YOLOv8s-OBB** on real annotated aerial images. Saves a readable accuracy report, CSV/JSON metrics, per-image predictions, and visual overlays. Uses pretrained weights; does not fine-tune.

An oriented box estimates the vehicle's **undirected long axis**, not which end is the front. Its angle is ambiguous by 180°. You can plan two candidate end viewpoints, but determining a visible plate requires front/rear keypoints, a classifier, or plate detection. Image-plane angle also needs camera/world geometry before it becomes a world heading.

## Completed baseline

**DOTA8 annotation warning:** Image `0000` (`P0861__1024__0___1648`) visibly contains many parked cars, but its supplied labels annotate boats/harbors and no cars. YOLO26 saved no vehicle predictions for this image at confidence >= 0.001. Its missed cars therefore do not appear in false-negative counts. DOTA8 vehicle scores below measure only supplied labels and are NOT valid estimates of actual vehicle recall or accuracy. Do not use them to compare models.

The verified run is in [results/verified/REPORT.md](results/verified/REPORT.md), with [CSV metrics](results/verified/metrics.csv) and a [side-by-side example](results/verified/comparison.jpg). It contains 3 models × 2 datasets (8 DOTA smoke images and 48 VEDAI images). Eight tests passed. These are exploratory results, not a final model selection.

## Additional drone dataset run

[DroneVehicle report](results/dronevehicle/REPORT.md) evaluates the same three pretrained models on **128 RGB validation images** with 1,979 vehicle annotations, including 1,653 cars. This uses a fixed random seed of 42, sampled before inference from 1,220 eligible images. The other 249 validation images contain horizontal-box annotations and are excluded as whole images, not by dropping individual vehicles. No training or threshold tuning is performed.

Original source: [VisDrone/DroneVehicle](https://github.com/VisDrone/DroneVehicle). Download mirror: [McCheng/DroneVehicle](https://huggingface.co/datasets/McCheng/DroneVehicle), pinned to revision `947bd13f002857eb79a3e5b4feb2c6aca453ade7`; the archive SHA-256 is verified. RGB images use `valimg` with `vallabel`, not the infrared streams. Original polygons and 100-pixel white borders are retained. Ground-truth spot checks are saved in `data/dronevehicle/label-audit.jpg`; these do not guarantee all labels are complete. Samples include dark scenes as well as daytime images. This subset is exploratory, not an official benchmark score.

```bash
.venv/bin/python -m benchmark.prepare_dronevehicle --limit 128 --seed 42
.venv/bin/python -m benchmark.run --config configs/dronevehicle.json --output results/dronevehicle-repeat
```

All 128 overlays per model are saved with thicker boxes. Numeric image filenames correspond to positions in the saved dataset manifest. Metrics use the same 1024 input size and fixed thresholds as the previous run. Reports retain generic road-vehicle AP and separately report passenger-car recall.

## DETR comparison

The [DETR report](results/detr/REPORT.md) compares RT-DETR-L and RF-DETR Medium with a COCO YOLO26s checkpoint and the three existing DOTA YOLO OBB checkpoints. It uses the same 128 DroneVehicle RGB and 48 VEDAI images as the earlier runs. The shared metric uses native horizontal detections and the enclosing horizontal rectangles of rotated annotations and predictions. All results use a single road-vehicle class. The COCO checkpoints contribute `car`, `truck` and `bus` predictions, while the DOTA checkpoints contribute `small vehicle` and `large vehicle` predictions. See the report for input sizes and training provenance.

Install the optional dependency and rerun with the prepared manifests and checkpoints:

```bash
.venv/bin/pip install -r requirements-detr.txt
.venv/bin/python -m benchmark.run --config configs/detr.json --output results/detr-repeat
```

The checkpoint files are `rtdetr-l.pt`, `rf-detr-medium.pth`, `yolo26s.pt` and the three `*-obb.pt` files in `models/`. The [Ultralytics RT-DETR documentation](https://docs.ultralytics.com/models/rtdetr) and [RF-DETR repository](https://github.com/roboflow/rf-detr) describe their published weights.

## Run

Python 3.13 was used for the included run. Commands assume the project root.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m benchmark.prepare --dataset all --limit 48
.venv/bin/python -m pytest -q
.venv/bin/python -m benchmark.run --output results/my-run
```

The prepared environment and downloaded data are already present after the initial setup. To repeat, run only the last command with a fresh output folder. Use `--device cpu` if CUDA is unavailable, or `--device 0` for the first GPU. Default `auto` detects CUDA. Output folders are never overwritten. The first run downloads model weights into `models/`. The complete installed package versions are in `requirements-lock.txt`.

Adjust `configs/benchmark.json` for models, input resolution, confidence thresholds, sample images saved, and dataset manifests. AP uses a low prediction threshold; displayed images and operational precision/recall use a separately recorded threshold. A model failure is reported and causes a nonzero exit code, rather than silently substituting a different model.

## Included datasets

| Dataset | Acquisition | Role |
|---|---|---|
| DOTA8 train + validation | Official Ultralytics archive, 8 images | Pipeline smoke test only: includes training examples; all weights are DOTA-pretrained |
| VEDAI 512 RGB | Original GREYC server; first 48 RGB images in archive volume 1 | Small independent-source exploratory sample; not the official VEDAI test protocol |

VEDAI is aerial imagery, not a dedicated low-altitude drone parking-lot dataset. The convenience sample is not randomly selected or geographically representative. The downloader reads the original tar stream only until enough RGB images have arrived, avoiding a 1.3 GB full archive download. Original per-image corner annotations are retained in pixel coordinates. Both negative images and images containing only excluded categories remain in evaluation.

Targets are a **merged road-vehicle group**, because DOTA's pretrained labels do not distinguish passenger cars from other small vehicles. Model predictions combine `small-vehicle` and `large-vehicle`. VEDAI ground truth combines car (1), truck (2), camping car (5), van (9), and pickup (11). Tractor, boat, plane and unspecified other-vehicle labels are excluded; a road-vehicle prediction on one of those is a false positive. Separate source-class recalls include **car recall**, but are not car classification accuracy. Use labeled car-only fine-tuning to obtain a passenger-car classifier.

Dataset sources and original terms:

- [VEDAI original downloads, paper and terms](https://downloads.greyc.fr/vedai/)
- [DOTA8 description](https://docs.ultralytics.com/datasets/obb/dota8/)
- [DOTA original terms and definitions](https://captain-whu.github.io/DOTA/dataset.html) — academic use only for images/annotations.
- [Ultralytics OBB model documentation and license details](https://docs.ultralytics.com/tasks/obb/) — AGPL-3.0/Enterprise model licensing.

For broader testing, acquire [DroneVehicle RGB](https://github.com/VisDrone/DroneVehicle) and [CARPK](https://lafi.github.io/LPN/) from their original providers. DroneVehicle has rotated labels; CARPK has horizontal boxes and **must not be treated as orientation ground truth**. Keep datasets that were used for fine-tuning separate from external evaluation. Partition new drone data by flight/site, not neighboring frames.

## Results

Each `results/<run>/` contains:

- `REPORT.md`: metrics, methodology, provenance, limitations and environment.
- `metrics.csv`: spreadsheet-compatible metric table (fractions from 0 to 1).
- `summary.json`: full configuration, checkpoint hashes and timings.
- `manifests/*.json`: exact evaluated image IDs, SHA-256 hashes and annotations.
- `<model>/<dataset>/predictions.json`: polygons, confidence and undirected angle.
- `<model>/<dataset>/images/*.jpg`: green ground truth, orange predictions and cyan axes.

The custom evaluator uses exact convex polygon IoU and confidence-ordered, one-to-one matching. AP is 101-point interpolated AP at IoU 0.50 through 0.95. It is **not** an official COCO/DOTA evaluation implementation. Precision, recall, F1 and FP/image use confidence 0.25 and IoU 0.50 by default. Axis MAE applies only to matched targets with aspect ratio >= 1.2, to avoid meaningless near-square angles. Missing/degenerate annotations fail validation; no-target AP is null rather than 100%.

Timing uses batch size 1, FP32, and two warmups per dataset. It includes prediction preprocessing/inference/postprocessing and synchronization, excludes image reading and visualization, and is not end-to-end flight latency. End-to-end YOLO26 and older NMS models may have different suppression behavior. All configuration is recorded.

## Add your own oriented dataset

Create a manifest like `data/vedai/manifest.json` and add its path to the config:

```json
{
  "name": "my-held-out-flight",
  "source": "own drone",
  "split": "held-out site and flight",
  "target": "road vehicles",
  "training_overlap": "not used for training",
  "limitations": "daylight only",
  "images": [{
    "id": "frame001",
    "image": "data/my-flight/frame001.jpg",
    "sha256": "SHA256_OF_THE_IMAGE",
    "objects": [{
      "polygon": [[100,100], [140,110], [135,130], [95,120]],
      "source_class": "car",
      "ignore": false
    }]
  }]
}
```

Paths are relative to this project. Polygons use original-image pixel coordinates and four convex corners. Use `sha256sum` to compute image hashes. Every annotated target goes in `objects`; an empty list is a valid negative image. `ignore: true` suppresses predictions overlapping that object at the evaluation IoU threshold. Never rotate horizontal labels by guesswork to create OBB ground truth.

No aggregate across datasets is used to select a winner. Inspect false negatives and false positives, then evaluate on independent footage at your intended altitude and camera settings.
