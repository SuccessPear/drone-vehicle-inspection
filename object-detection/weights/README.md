# Fine-tuned OBB vehicle detectors (DroneVehicle RGB)

These are Ultralytics OBB models. Each started from the official DOTA-pretrained weights and was fine-tuned for 20 epochs at 640 on the DroneVehicle RGB train split, with one class, `vehicle` (car, truck, bus, van and freight car merged). Training details and evaluation are in [`../docs/edge-obb-report.md`](../docs/edge-obb-report.md).

| File | Model | Format | DroneVehicle val AP50 / AP50-95 (@640) | Size |
|---|---|---|---|---:|
| `yolo11n-obb-dv640.pt` | **yolo11n (recommended)** | PyTorch | 88.5 / 51.5 | 5.6 MB |
| `yolo26n-obb-dv640.pt` | yolo26n | PyTorch | 89.3 / 52.3 | 5.7 MB |
| `yolov8n-obb-dv640.pt` | yolov8n | PyTorch | 88.5 / 51.3 | 6.4 MB |
| `yolo11s-obb-dv640.pt` | yolo11s | PyTorch | 90.2 / 53.8 | 19.8 MB |
| `yolo11n-obb-dv640-640.onnx` | yolo11n | ONNX, fixed 1×3×640×640 | 88.5 / 51.5 | 10.8 MB |
| `yolo26n-obb-dv640-640.onnx` | yolo26n | ONNX, fixed 1×3×640×640 | 89.4 / 52.3 | 10.0 MB |
| `yolov8n-obb-dv640-640.onnx` | yolov8n | ONNX, fixed 1×3×640×640 | 88.8 / 51.8 | 12.5 MB |

Full checksums (`sha256sum -c` format):

```
1f01ccd548004ded1a2e613d523244b1be7c549ca677c1414b6a8ade67d85cde  yolo11n-obb-dv640.pt
d55a23e2bea360a0898e49e8f1e1434eab247805f2eabf07f34c123620e4a9f9  yolo26n-obb-dv640.pt
f4b0a0fdcda87cc905388f7669a48430bb4862703461968f0d4ded31dc24f061  yolov8n-obb-dv640.pt
2a7199a36a0f60f9f2c7133463df704841ffa4834173b2aec6716cb36a5da325  yolo11s-obb-dv640.pt
6be7eb4f26070b129d807e0bb16737555605c6beccd40d5d96aaf33418e7d837  yolo11n-obb-dv640-640.onnx
4a667b701a36889551b230230232c41c0c7af229bd39f35173f6da8e24f97b94  yolo26n-obb-dv640-640.onnx
efd4970b84df571869978f54e08a961ef41493e6cd50312fb2820ce5f9c22473  yolov8n-obb-dv640-640.onnx
```

## Use

```python
from ultralytics import YOLO
model = YOLO('yolo11n-obb-dv640.pt')            # or the .onnx file
result = model.predict('frame.jpg', imgsz=640, conf=0.25)[0]
polygons = result.obb.xyxyxyxy                   # 4-corner oriented boxes
```

**Compare all models on one image** with [`compare.py`](compare.py). It writes a grid image plus one full-size overlay per model, and prints each model's count and time:

```bash
pip install ultralytics opencv-python
python compare.py frame.jpg                         # every .pt/.onnx in this folder -> frame_compare.jpg
python compare.py frame.jpg --imgsz 1280 --output out/result.jpg
python compare.py frame.jpg --models yolo11n-obb-dv640.pt yolo26n-obb-dv640.pt
```

The box's long axis is undirected (180° ambiguous). It is not a heading.

**On a Jetson:** build a TensorRT engine on the device itself. Engines are tied to the GPU and the TensorRT version.

```bash
yolo export model=yolo11n-obb-dv640.pt format=engine imgsz=640 half=True          # FP16 (recommended)
yolo export model=yolo11n-obb-dv640.pt format=engine imgsz=640 int8=True data=<calibration dataset.yaml>
```

FP16 matched FP32 accuracy in our tests. INT8 post-training quantization lost about 2 AP50, mostly on night frames.

## Intended input

Top-down drone frames where cars are about 40–60 px long after resizing to 640. For an ~82° HFOV camera fed the full frame, that is about 30–60 m altitude. Accuracy drops on other scales and domains (VEDAI: 20–49 AP50), so validate on your own footage.

## Licence

- Fine-tuned from Ultralytics weights, so the weights fall under **AGPL-3.0** (or an Ultralytics enterprise licence).
- Trained on [DroneVehicle](https://github.com/VisDrone/DroneVehicle). Check its terms before any commercial use.
