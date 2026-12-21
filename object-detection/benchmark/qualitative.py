"""Run several OBB models on unlabeled images and save overlays for visual inspection.

No ground truth: outputs are for eyeballing generalization (counts are detections, not accuracy).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from benchmark.prepare import ROOT

# name, checkpoint, imgsz, accepted classes
MODELS = [
    ('zeroshot-yolo11n@1024', 'yolo11n-obb.pt', 1024, {'small vehicle', 'large vehicle'}),
    ('zeroshot-yolov8m@1024', 'yolov8m-obb.pt', 1024, {'small vehicle', 'large vehicle'}),
    ('finetuned-yolo11n@640', 'yolo11n-obb-dv640.pt', 640, {'vehicle'}),
    ('finetuned-yolo11n@1280', 'yolo11n-obb-dv640.pt', 1280, {'vehicle'}),
    ('finetuned-yolo26n@640', 'yolo26n-obb-dv640.pt', 640, {'vehicle'}),
    ('finetuned-yolo26n@1280', 'yolo26n-obb-dv640.pt', 1280, {'vehicle'}),
    ('finetuned-yolo11s@1280', 'yolo11s-obb-dv640.pt', 1280, {'vehicle'}),
]


def draw(image, polygons, title):
    out = image.copy()
    for polygon in polygons:
        cv2.polylines(out, [np.round(polygon).astype(np.int32)], True, (0, 140, 255), max(2, image.shape[1] // 800))
    cv2.rectangle(out, (0, 0), (out.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(out, f'{title}: {len(polygons)} vehicles', (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('images', type=Path, help='Folder of images (index.tsv optional)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--confidence', type=float, default=0.25)
    parser.add_argument('--models', nargs='+', help='Subset of model setting names (default: all with weights present)')
    args = parser.parse_args()
    chosen = [m for m in MODELS if (args.models is None or m[0] in args.models) and (ROOT / 'models' / m[1]).exists()]
    args.output.mkdir(parents=True, exist_ok=False)
    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    images = {p.stem: cv2.imread(str(p)) for p in files}
    panels = {stem: [] for stem in images}
    counts = {stem: {} for stem in images}
    device = '0' if torch.cuda.is_available() else 'cpu'
    for name, weights, size, classes in chosen:
        model = YOLO(str(ROOT / 'models' / weights))
        for stem, image in images.items():
            result = model.predict(image, imgsz=size, conf=args.confidence, device=device, verbose=False)[0]
            keep = [model.names[int(c)].replace('-', ' ').lower() in classes for c in result.obb.cls.cpu().tolist()]
            polygons = [p for p, k in zip(result.obb.xyxyxyxy.cpu().numpy(), keep) if k]
            panel = draw(image, polygons, name)
            cv2.imwrite(str(args.output / f'{stem}__{name}.jpg'), panel, [cv2.IMWRITE_JPEG_QUALITY, 90])
            panels[stem].append(panel)
            counts[stem][name] = len(polygons)
        del model
    for stem, items in panels.items():
        h, w = items[0].shape[:2]
        scale = 960 / w
        small = [cv2.resize(p, (960, int(h * scale))) for p in items]
        while len(small) % 2:
            small.append(np.zeros_like(small[0]))
        grid = np.vstack([np.hstack(small[i:i + 2]) for i in range(0, len(small), 2)])
        cv2.imwrite(str(args.output / f'{stem}__GRID.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    (args.output / 'counts.json').write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
