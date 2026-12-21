# Edge car detection with oriented boxes from drone view: research and benchmark report

December 2026. Scope: find oriented-box (OBB) vehicle detectors that can run on a drone's edge computer (target: NVIDIA Jetson). Measure them on public drone data, check that they generalize to unseen car-park photos, and test quantization.

## 1. Recommendation

**Deploy fine-tuned YOLO11n-OBB at 640 input as a TensorRT FP16 engine.** Fly the route top-down (nadir), at an altitude where a car is about 40–60 px long in the frame resized to 640. For a typical 82° HFOV drone camera that is about 30–60 m.

| Choice | Why |
|---|---|
| Nano model (≈2.7M params, 5.6 MB) | Within 1.6 AP50 of the small model, at ~3.5× fewer parameters |
| Fine-tuned on DroneVehicle | Zero-shot DOTA weights recall only 26–37% of drone-view cars; fine-tuned reaches 85% |
| TensorRT FP16 | Same accuracy as FP32, ~40% lower latency |
| INT8 only if forced | −2 AP50, almost all on night frames (daytime ≤ −0.5) |
| yolo11n over yolo26n | yolo26n scores +0.8 AP50 on val, but missed a full row of white cars on an unseen car-park tile. yolo11n missed fewer cars, though it drew more false boxes on snow. The two are close: decide on your own footage. |

## 2. Approach landscape (literature)

Published numbers are quoted from the sources and were **not reproduced here** unless noted.

| Family | Edge fit | Reported numbers | Tested here? |
|---|---|---|---|
| Ultralytics YOLOv8/11/26-OBB n/s/m | Native ONNX/TensorRT export, Jetson support | YOLO11n on Orin Nano reported ≈37–145 FPS depending on setup; INT8 often adds little over FP16 ([EdgeAIStack](https://edgeaistack.ai/blog/yolo-tensorrt-jetson-fp16-vs-int8-2026/), [AgriJetsonBench](https://arxiv.org/pdf/2608.00927)) | **Yes**: all 9 zero-shot, 4 fine-tuned |
| RTMDet-R-tiny (mmrotate) | 4.88M params, 20.45 GFLOPs | DOTA mAP50 75.36, 4.40 ms TRT-FP16 on 2080Ti ([RTMDet](https://arxiv.org/pdf/2212.07784), [rotated_rtmdet](https://github.com/VisionXLab/point2rbox-mmrotate), [RTMDet-R2](https://github.com/Zeba-Xie/RTMDet-R2)) | No: mmcv/mmrotate not buildable on torch 2.15 / CUDA 13 |
| PP-YOLOE-R s (PaddlePaddle) | TensorRT via Paddle | 69.8 FPS TRT-FP16 on 2080Ti at 1024 ([PP-YOLOE-R](https://arxiv.org/abs/2211.02386)) | No: Paddle stack incompatible with this env |
| FCOSR-tiny | Anchor-free, Jetson-tested | 73.93 mAP, 10.68 FPS on Xavier NX ([FCOSR](https://arxiv.org/pdf/2111.10780)) | No |
| Edge vs cloud OBB study | — | Recommends YOLO*n-OBB or RTMDet-tiny for edge ([udc.gal](https://revistas.udc.gal/index.php/JA_CEA/article/download/13834/9697)) | — |
| DroneVehicle-specific YOLO variants | Small, research code | NightSight-Lite: YOLO11n-OBB zero-shot 0.393 mAP50 on DroneVehicle ([repo](https://github.com/aayushbishtt/UAV-drone-nightsight-lite)); MSDGFM-YOLO11n-OBB ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13709403)); LEAF-YOLO ([repo](https://github.com/highquanglity/LEAF-YOLO)) | No (YOLO baseline covers the same backbone) |
| RGB+IR fusion | Needs a thermal camera | [M2I2HA](https://arxiv.org/pdf/2601.14776), [DMM](https://arxiv.org/pdf/2407.08132) | No: RGB-only drone assumed |

Related datasets: [DroneVehicle on Kaggle in YOLO-OBB form](https://www.kaggle.com/datasets/redzapdos123/dronevehicle-dataset-yolov11-obb), [CARPK](https://lafi.github.io/LPN/) (nadir car parks, ~40 m, horizontal boxes only, academic EULA), DLR VETRA, [EAGLE](https://arxiv.org/pdf/2007.06124).

## 3. Setup

- Hardware: RTX 4060 Laptop GPU (8 GB). Engines are GPU-specific, so latency here is a *relative* guide; rebuild and re-time on the Jetson.
- Evaluation set: **DroneVehicle RGB val, 1,220 images** (all val images with oriented labels only; 249 with horizontal-box labels excluded as whole images, never re-labelled). Plus VEDAI for out-of-domain checks.
- Metric: exact polygon IoU, one-to-one matching, 101-point AP (AP50, AP50:95); P/R at confidence 0.25. Single merged road-vehicle class. Not the official DOTA evaluator.
- Illumination bands by mean gray level: dark < 30 (312 images), dim 30–80 (308), bright ≥ 80 (600).
- Fine-tuning: DroneVehicle RGB train (14,144 images, 743 held out as a monitor split, seed 42), single class `vehicle`, 20 epochs at 640, rotation ±180°, flips. Started from DOTA-pretrained weights.

## 4. Results

### 4.1 Zero-shot (DOTA-pretrained weights, no fine-tuning)

| Model @1024 | DroneVehicle AP50 | AP50-95 | Recall | Dark / Dim / Bright AP50 | VEDAI AP50 |
|---|---:|---:|---:|---|---:|
| yolov8n | 47.0 | 26.4 | 33 | 11.3 / 42.4 / 73.5 | 75.0 |
| yolov8s | 50.8 | 28.3 | 35 | 13.2 / 47.1 / 77.3 | 73.7 |
| yolov8m | **53.0** | 30.4 | 37 | 13.0 / 50.5 / 80.5 | 77.4 |
| yolo11n | 42.3 | 23.7 | 28 | 5.6 / 33.5 / 71.2 | 75.9 |
| yolo11s | 48.1 | 27.3 | 32 | 10.2 / 44.8 / 75.1 | 76.0 |
| yolo11m | 51.1 | 29.8 | 36 | 11.2 / 49.4 / 78.6 | 78.0 |
| yolo26n | 46.1 | 26.7 | 34 | 8.6 / 36.8 / 75.8 | 73.5 |
| yolo26s | 45.8 | 26.2 | 31 | 8.1 / 34.3 / 75.4 | 73.9 |
| yolo26m | 50.4 | 28.9 | 35 | 12.7 / 51.1 / 75.1 | 76.5 |

- Precision is high (89–96%) but recall is low: DOTA weights miss most drone-view cars, and almost all dark-frame cars.
- Input size (640 / 1024 / 1280) changes DroneVehicle AP50 by ≤ 1.5 points.
- Conclusion: zero-shot is not deployable; fine-tuning is required.

![AP50 by frame brightness: zero-shot vs fine-tuned FP16 vs INT8](images/ap50-by-brightness.png)

### 4.2 Fine-tuned (DroneVehicle val, 640 input)

| Model | AP50 | AP50-95 | Recall | Dark / Dim / Bright AP50 | Params file |
|---|---:|---:|---:|---|---:|
| yolo11n | 88.5 | 51.5 | 85.2 | 70.8 / 90.4 / 97.3 | 5.6 MB |
| yolo26n | 89.3 | 52.3 | 86.3 | 72.8 / 90.7 / 97.4 | 5.7 MB |
| yolov8n | 88.5 | 51.3 | 84.6 | 70.7 / 90.5 / 97.3 | 6.4 MB |
| yolo11s | 90.2 | 53.8 | 87.4 | 74.2 / 92.2 / 97.6 | 19.8 MB |

- Fine-tuning raises AP50 from ~42–53 to ~89, and dark-frame AP50 from 6 to 71 (yolo11n). Dark cars are learnable; they were not a label ceiling.
- Box-axis error ≈ 2.5°. The OBB axis is **undirected** (180° ambiguous): it is not a heading.
- Domain shift: on VEDAI (different sensor and altitude), fine-tuned yolo11n drops to 20.2 AP50 at 640 and 49.4 at 832. Fine-tuning specializes the model to DroneVehicle scale and look, so validate on your own footage.
- yolo26s fine-tuning stalled at epoch 2 and was abandoned (not needed for an edge target).

### 4.3 Quantization (TensorRT 10.16, idle GPU)

| Model | Format | AP50 | AP50-95 | Dark AP50 | Bright AP50 | Latency (ms) | File (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| yolo11n | PyTorch FP32 | 88.5 | 51.5 | 70.8 | 97.3 | 8.3 | 5.6 |
| yolo11n | **TRT FP16** | **88.5** | **51.5** | **70.8** | **97.4** | **4.6** | 7.8 |
| yolo11n | TRT INT8 | 86.7 | 48.5 | 66.5 | 96.9 | 4.3 | 5.0 |
| yolo26n | TRT FP16 | 89.3 | 52.3 | 72.8 | 97.5 | 4.6 | 7.6 |
| yolo26n | TRT INT8 | 87.4 | 50.2 | 67.8 | 97.2 | 4.5 | 5.3 |
| yolov8n | TRT FP16 | 88.8 | 51.8 | 71.3 | 97.3 | 4.6 | 8.0 |
| yolov8n | TRT INT8 | 86.8 | 48.8 | 66.7 | 96.9 | 4.0 | 4.7 |

yolo11n at 1280 input: FP32 85.5 / FP16 85.4 / INT8 84.7 AP50, 14.9 / 11.5 / 10.9 ms. (DroneVehicle cars are oversized at 1280, so absolute AP is lower; 1280 is meant for higher-altitude frames.)

- Latency is end to end per image (preprocess, inference, NMS), batch 1.
- **FP16 is free:** accuracy is identical and it is ~40% faster than FP32.
- **INT8 post-training quantization** (calibrated on 743 train-side images) costs ~2 AP50 and ~3 AP50-95, concentrated on dark frames (−4 to −5). Bright frames lose ≤ 0.5. Angle accuracy is unchanged.
- At nano size, INT8 saves only 0.1–0.7 ms over FP16 on this GPU, because time is dominated by pre/post-processing. Untested ways to recover the INT8 loss: calibrate with more night frames, or use quantization-aware training.
- ONNX FP32 matched PyTorch accuracy; it ran on CPU here (onnxruntime CUDA provider missing a library), at 33–42 ms/image. That is a usable CPU fallback figure.

![Accuracy vs latency for each model and format](images/quantization-accuracy-vs-latency.png)

### 4.4 Generalization check on unseen web photos

The concern was that the model had overfit to DroneVehicle. To check, I ran it on public Wikimedia Commons drone photos of car parks. These are unlabelled, so counts were checked by eye.

**Mixed / oblique views (10 photos):** the main failure is **scale**, not overfitting. At 1280 the fine-tuned models beat zero-shot. At 640 distant cars become too small. Very high altitude and far-field oblique cars are missed.

**Top-down (nadir) tiles at matched scale:** photos were rescaled so cars are ~50 px, the training median. This gave 10 tiles; 7 of them come from one site, so this is a sanity check, not a benchmark.

| Tile | Zero-shot v8m @1024 | FT 11n @640 (cars too small) | **FT 11n @1280** | FT 26n @1280 |
|---|---:|---:|---:|---:|
| 02-23 (~200 cars) | 211 | 146 | **200** | 201 |
| 01-28 | 122 | 45 | **112** | 115 |
| 01-33 (~25 cars) | 23 | 17 | **24** | 7 |
| 06-02 / 06-03 (snow) | 0 / 2 | 16 / 18 | **16 / 20** | 16 / 17 |

- At the right scale, nadir detection works well.
- Fine-tuning is essential in conditions DOTA never covered, such as snow.
- Remaining errors: rooftop units occasionally boxed; cars under tree canopy missed.
- Counts include false positives, so read them together with the images below.

Each grid shows zero-shot yolov8m@1024 (top left), fine-tuned yolo11n@640 (top right), fine-tuned yolo11n@1280 (bottom left) and fine-tuned yolo26n@1280 (bottom right).

**Dense lot (tile 02-23):** all models except yolo11n@640 find nearly every car. At 640 the cars are too small after resizing.

![Dense car park, four models](images/nadir-02-23-grid.jpg)

**Snow (tile 06-03):** zero-shot finds 2 cars. The fine-tuned models find most of them. Note that yolo11n@1280 also boxes about 5 non-cars (road patches on the right, a long box on the left edge, a tyre-track area), so its count of 20 overstates it. yolo26n@1280 is the cleanest on this tile.

![Snowy car park, four models](images/nadir-06-03-grid.jpg)

**White cars (tile 01-33):** yolo26n@1280 misses the row of white cars that the other models find.

![Row of white cars, four models](images/nadir-01-33-grid.jpg)

*Overlay images are derivative works of Wikimedia Commons photos, licensed CC BY-SA 4.0: [Bell Works Top-Down Vertical (110125)](https://commons.wikimedia.org/wiki/File:Bell_Works_Top-Down_Vertical_%28110125%29.jpg), [Bell Works Complex Top-Down Aerial (110125)](https://commons.wikimedia.org/wiki/File:Bell_Works_Complex_Top-Down_Aerial_%28110125%29.jpg), [Dülmen, Sportzentrum Süd, Parkplatz -- 2026 -- 0223](https://commons.wikimedia.org/wiki/File:D%C3%BClmen%2C_Sportzentrum_S%C3%BCd%2C_Parkplatz_--_2026_--_0223.jpg). Authors are credited on the linked pages. The photos were rescaled and cropped, and detection boxes were drawn on them.*

## 5. Flight and deployment guidance

- **Geometry:** with the whole frame resized to the network input and an ~82° HFOV camera, car length in pixels ≈ 1655 / altitude (m) at 640 input. Target 40–60 px, which is ≈ 30–60 m at 640. At 1280 input the altitude doubles, but the cost is ~2.5× per frame. Above that, tile the frame instead of shrinking it.
- **Fly nadir.** It matches the training data, avoids far-field small cars, and makes OBBs tight.
- **On the Jetson:** rebuild engines with `python -m benchmark.export yolo11n-obb-dv640.pt --imgsz 640 --formats fp16 int8`, then re-time. Engines from this laptop will not load there.

## 6. Limitations and next steps

1. No labelled ground truth from the user's own drone. **Next:** label 200–300 nadir frames at the chosen altitude. They serve as the real evaluation set and as fine-tuning data.
2. CARPK (nadir car parks, 90k cars) would give a larger nadir check. It needs an academic EULA request at the CARPK site. Its labels are horizontal, so it can only be scored with horizontal-box IoU.
3. No Jetson latency measured: all timing is from an RTX 4060 Laptop.
4. RTMDet-R-tiny, PP-YOLOE-R and FCOSR were not run (framework incompatibility). They are worth a test only if YOLO11n misses the accuracy target on real footage.
5. Night flights: if needed, compare INT8 with night-weighted calibration or QAT, or consider a thermal camera (RGB+IR fusion papers above).

## 7. Reproducing

All commands run from `object-detection/`. `results/`, `models/` and `data/` are gitignored, so paths below exist only on the machine that ran them.

```bash
.venv/bin/python -m benchmark.prepare_dronevehicle --name dronevehicle-val-all --limit 1220 --seed 42  # all 1,220 eligible val images
.venv/bin/python -m benchmark.prepare_train                                      # YOLO-OBB train/monitor split
.venv/bin/python -m benchmark.train --weights yolo11n-obb.pt --name yolo11n-obb-dv640 --epochs 20
PYTHONPATH=.extras-trt .venv/bin/python -m benchmark.export yolo11n-obb-dv640.pt --imgsz 640
.venv/bin/python -m benchmark.run --config configs/edge-zeroshot.json   --output results/<new>
.venv/bin/python -m benchmark.run --config configs/edge-quant-clean.json --output results/<new>
.venv/bin/python -m benchmark.analyze results/<run> --output results/<bands>.csv
.venv/bin/python -m benchmark.qualitative data/web-carpark/nadir-tiles --output results/<new> [--models ...]  # overlay grids
```

Local result folders: `results/edge-zeroshot/`, `results/edge-ft-yolo11n/`, `results/edge-quant/` (+ `-clean`, `-1280`), `results/edge-analysis/`, `results/web-carpark/`, `results/web-carpark-nadir/`, `results/train/`.
