"""Run every model in this folder on one image and save a side-by-side comparison grid.

Usage:
    pip install ultralytics opencv-python
    python compare.py frame.jpg                      # all .pt and .onnx models next to this script
    python compare.py frame.jpg --imgsz 1280 --conf 0.3 --output result.jpg
    python compare.py frame.jpg --models yolo11n-obb-dv640.pt yolo26n-obb-dv640.pt

Writes <output> (the grid), plus one full-size overlay per model in <output stem>_panels/.
ONNX files have a fixed 640x640 input, so they run at 640 whatever --imgsz is.
Box colour encodes confidence (yellow = low, red = high). The long box axis is undirected (not a heading).
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent


def color_for(score):
    # yellow (low) -> red (high), BGR
    t = float(np.clip((score - 0.25) / 0.75, 0, 1))
    return 0, int(220 * (1 - t)), 255


def draw(image, polygons, scores, title):
    out = image.copy()
    thickness = max(2, image.shape[1] // 800)
    for polygon, score in zip(polygons, scores):
        cv2.polylines(out, [np.round(polygon).astype(np.int32)], True, color_for(score), thickness)
    bar = max(40, image.shape[0] // 25)
    cv2.rectangle(out, (0, 0), (out.shape[1], bar), (0, 0, 0), -1)
    cv2.putText(out, title, (10, int(bar * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, bar / 45, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def grid(panels, width=960, columns=2):
    h, w = panels[0].shape[:2]
    size = (width, int(h * width / w))
    small = [cv2.resize(p, size, interpolation=cv2.INTER_AREA) for p in panels]
    while len(small) % columns:
        small.append(np.zeros_like(small[0]))
    return np.vstack([np.hstack(small[i:i + columns]) for i in range(0, len(small), columns)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('image', type=Path)
    parser.add_argument('--models', nargs='+', type=Path, help='Model files (default: every .pt/.onnx beside this script)')
    parser.add_argument('--imgsz', type=int, default=640, help='Network input size for .pt models (640 matches training)')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--device', default=None, help="e.g. 0 or cpu (default: auto)")
    parser.add_argument('--output', type=Path, help='Grid path (default: <image stem>_compare.jpg)')
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f'Cannot read image: {args.image}')
    models = args.models or sorted(p for p in HERE.iterdir() if p.suffix in {'.pt', '.onnx'})
    if not models:
        parser.error('No model files found')
    output = args.output or args.image.with_name(f'{args.image.stem}_compare.jpg')
    panel_dir = output.with_name(f'{output.stem}_panels')
    panel_dir.mkdir(parents=True, exist_ok=True)

    panels = []
    for path in models:
        model = YOLO(str(path), task='obb')
        size = 640 if path.suffix == '.onnx' else args.imgsz
        settings = dict(imgsz=size, conf=args.conf, verbose=False)
        if args.device is not None:
            settings['device'] = args.device
        model.predict(image, **settings)  # warm-up
        start = time.perf_counter()
        result = model.predict(image, **settings)[0]
        ms = 1000 * (time.perf_counter() - start)
        polygons = result.obb.xyxyxyxy.cpu().numpy()
        scores = result.obb.conf.cpu().numpy()
        title = f'{path.name} @{size}: {len(polygons)} vehicles, {ms:.0f} ms'
        print(title)
        panel = draw(image, polygons, scores, title)
        cv2.imwrite(str(panel_dir / f'{path.stem}.jpg'), panel, [cv2.IMWRITE_JPEG_QUALITY, 90])
        panels.append(panel)

    cv2.imwrite(str(output), grid(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f'Saved {output} and {len(panels)} panels in {panel_dir}/')


if __name__ == '__main__':
    main()
