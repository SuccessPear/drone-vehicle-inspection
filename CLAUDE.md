# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Drone prototype pipeline for parked vehicles. It has three stages, each in an **independent Python project** with its own `.venv`, `requirements.txt`, README, and gitignored `data/`, `models/`, `results/`:

1. `object-detection/` (package `benchmark`): aerial survey. Benchmarks pretrained oriented-box (OBB) detectors (YOLO26/11/v8-OBB, plus an optional DETR comparison) on DOTA8, VEDAI and DroneVehicle.
2. `vehicle-inspection/` (package `inspection`): close pass. Default path: monocular 3D cuboid (YOLOX MonoFlex ONNX) from a calibrated image or video. Legacy path: `inspection.run` (YOLO26 car + ByteTrack + vehicle-part and plate detectors, which compute a pixel aim point and plate crop).
3. `plate-ocr/` (package `plate_ocr`): OCR on pre-cropped plates (FastPlateOCR CCT-S / MobileViT v2, PP-OCRv5 via RapidOCR), with simulated degradation conditions.

The projects share no code. The stages connect only through files, for example a saved plate crop from `vehicle-inspection` goes into a `plate-ocr` manifest. Each module is executed with `python -m`, and **commands must run from that subproject's root** because paths are resolved relative to it (`ROOT` in each `prepare.py`).

Because `data/`, `models/` and `results/` are gitignored, links in the READMEs to `results/...` resolve only in an environment where the runs were done. In a fresh checkout, run `prepare` first, which downloads and verifies data by SHA-256. Weights download on first use.

## Commands

Run each from its subproject directory:

```bash
# setup (per project)
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# vehicle-inspection first needs CPU torch:
#   .venv/bin/pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu

# object-detection
.venv/bin/python -m benchmark.prepare --dataset all --limit 48
.venv/bin/python -m benchmark.prepare_dronevehicle --limit 128 --seed 42
.venv/bin/python -m benchmark.run --output results/<new-dir> [--config configs/dronevehicle.json] [--device cpu|0|auto]
.venv/bin/pip install -r requirements-detr.txt   # only for configs/detr.json

# tests (only object-detection has tests)
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest tests/test_metrics.py::test_rotated_iou_and_axis -q

# vehicle-inspection
.venv/bin/python -m inspection.prepare [--models-only]
.venv/bin/python -m inspection <image|video> --calibration data/kitti-demo-calibration.txt --output results/<new-dir>
.venv/bin/python -m inspection.evaluate3d --output results/<new-dir> --with-video
.venv/bin/python -m inspection.run data/kitti-demo.mp4 --target .5184 .7474 --output results/<new-dir>
.venv/bin/python -m inspection.evaluate --demo-results results/<run> --output results/<new-dir>

# plate-ocr
.venv/bin/python -m plate_ocr.prepare --limit 128 --seed 42
.venv/bin/python -m plate_ocr.run --output results/<new-dir> [--manifest data/my-crops.json]
```

**Output directories are never overwritten.** Always pass a fresh `--output` path. `plate_ocr.run` defaults to `results/benchmark`, which is the completed run.

## Architecture notes

- **Manifest-driven evaluation.** Each project's `prepare` writes a JSON manifest (image path, sha256, annotations, provenance fields such as `source`, `split`, `training_overlap`, `limitations`). The `run` and `evaluate` steps read only manifests. To add a dataset, write a manifest; the schemas are in the object-detection and plate-ocr READMEs.
- **Configs** (`object-detection/configs/*.json`) list models, datasets, `prediction_classes`, and thresholds. `confidence_floor` (0.001) is used for AP, and `report_confidence` (0.25) is used for P/R/F1 and overlays. A model's `backend` field (`yolo-obb` by default, or `yolo`, `rtdetr`, `rfdetr-medium`) selects its loader in `benchmark/run.py:load_detector`. Each backend returns `(polygon, score, label)` tuples. When horizontal and OBB models are compared, both are reduced to enclosing horizontal rectangles.
- **Custom metrics** (`benchmark/metrics.py`): exact convex-polygon IoU, confidence-ordered one-to-one matching, and 101-point AP at IoU .50:.95. This is not the official COCO/DOTA evaluator. Degenerate or missing annotations raise errors. AP with no targets is `null`, not 100%.
- **Every run is reproducible and self-documenting.** It writes `REPORT.md`, `metrics.csv`, `summary.json` (config, checkpoint hashes, timings, environment) and copies of the manifests. A model failure gives a nonzero exit instead of a silent fallback.
- **vehicle-inspection 3D path:** `box3d.py` contains `Camera` (KITTI P2 text or JSON with `width`, `height`, `camera_matrix`, and optional distortion), `Mono3D` (the ONNX model), and `VehicleBox`. `detect3d.py` is the CLI behind `python -m inspection`. Camera axes: X right, Y down, Z forward. Vehicle front is +X at yaw 0.
- **vehicle-inspection legacy path:** `perception.py:Inspector` merges car, part and plate detections into a front/rear view and an aim point. `run.py` handles target selection (a normalized point) and the video capture gate. A crop is saved only after the same track and end pass the gate for 3 consecutive frames with a plate ≥48 px wide (`--stable-frames`, `--minimum-plate-width`). A lost track never switches to a neighboring car.

## Domain constraints to preserve

- An OBB gives an **undirected** long axis, ambiguous by 180°. Never present it as a heading or as a front/rear call. In the 3D path, a 180° yaw flip can keep box IoU high, so yaw errors are reported separately.
- Target class is a merged **road-vehicle** group (DOTA `small-vehicle` + `large-vehicle`; VEDAI car, truck, camping car, van, pickup). Car recall is reported separately and is not classification accuracy.
- DOTA8 labels miss cars in image `0000`, so DOTA8 is a pipeline smoke test only and must not be used to compare models.
- Never rotate horizontal labels (for example CARPK) to fake OBB ground truth. DroneVehicle images that contain horizontal-box labels are excluded as whole images.
- Sampling uses fixed seeds (42). Dataset downloads are pinned (HF revision, archive SHA-256). Keep it that way.
