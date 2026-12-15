"""Cross-check whole-vehicle predictions against KITTI tracking cuboids."""
import argparse
from collections import Counter
import csv
import json
from statistics import median
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np

from .box3d import CALIBRATION_PATH, Camera, Mono3D, VehicleBox, draw_box, kitti_calibrations, volume_iou, yaw_error_deg
from .detect3d import detect_file
from .prepare import KITTI, ROOT, digest, download


def reference_boxes(sequences):
    path = download(KITTI + "data_tracking_label_2.zip", ROOT / "data/raw/kitti-tracking-labels.zip")
    references = {}
    with ZipFile(path) as archive:
        for sequence in sorted(set(sequences)):
            for line in archive.read(f"training/label_02/{sequence}.txt").decode().splitlines():
                values = line.split()
                if len(values) < 17 or values[2] != "Car":
                    continue
                frame, track = map(int, values[:2])
                x1, y1, x2, y2, h, w, length, x, y, z, yaw = map(float, values[6:17])
                if min(h, w, length, z) <= 0:
                    continue
                references[sequence, frame, track] = VehicleBox(
                    "car", 1., (x1, y1, x2, y2), (x, y - h / 2, z), (length, w, h), yaw,
                )
    return references


def box_iou(a, b):
    width = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.


def evaluate(output, confidence, video):
    rows = json.loads((ROOT / "data/kitti-eval.json").read_text())
    replay = json.loads((ROOT / "data/kitti-demo.json").read_text())["frames"]
    calibrations = kitti_calibrations(row["sequence"] for row in rows + replay)
    references = reference_boxes(row["sequence"] for row in rows)
    detector = Mono3D()
    records = []
    examples = Counter()
    for row in rows:
        prototype = references[row["sequence"], row["frame"], row["track"]]
        path = ROOT / row["image"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"Image does not match manifest: {path}")
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not read {path}")
        projection = calibrations[row["sequence"]]
        start = perf_counter()
        cars = [item for item in detector.predict(image, projection, confidence) if item.label == "car"]
        elapsed = (perf_counter() - start) * 1000
        prediction = max(cars, key=lambda item: box_iou(item.image_box, prototype.image_box), default=None)
        overlap = 0. if prediction is None else box_iou(prediction.image_box, prototype.image_box)
        matched = overlap >= .5
        record = {
            "sequence": row["sequence"], "frame": row["frame"], "track": row["track"],
            "reference_view": row["view"], "matched_2d": matched, "iou_2d": overlap,
            "iou_3d": volume_iou(prediction, prototype) if matched else None,
            "center_error_m": float(np.linalg.norm(np.subtract(prediction.center, prototype.center))) if matched else None,
            "depth_error_m": abs(prediction.center[2] - prototype.center[2]) if matched else None,
            "yaw_error_deg": yaw_error_deg(prediction.yaw, prototype.yaw) if matched else None,
            "inference_ms": elapsed, "truth": prototype.as_result(projection),
            "prediction": prediction.as_result(projection) if matched else None,
        }
        records.append(record)
        label = row["view"] if matched else "miss"
        if examples[label] < 4:
            draw_box(image, prototype, projection, reference=True)
            if matched:
                draw_box(image, prediction, projection)
            cv2.rectangle(image, (0, 0), (image.shape[1], 27), (24, 25, 30), -1)
            cv2.putText(image, f"KITTI {row['sequence']}/{row['frame']}   |   gray: reference   orange: front   blue: rear",
                        (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .46, (245, 245, 245), 1, cv2.LINE_AA)
            examples[label] += 1
            if not cv2.imwrite(str(output / f"{label}-{examples[label]}.jpg"), image):
                raise OSError("Could not save benchmark example")

    (output / "predictions.json").write_text(json.dumps(records, indent=2))
    with (output / "metrics.csv").open("w", newline="") as file:
        keys = [key for key in records[0] if key not in {"truth", "prediction"}]
        writer = csv.DictWriter(file, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    matched = [row for row in records if row["matched_2d"]]
    lines = [
        "# Whole-vehicle 3D box baseline", "",
        f"Ran the published YOLOX MonoFlex ONNX detector on **{len(records)}** selected cars from KITTI Tracking at a score cutoff of {confidence}. The 3D model ran on full RGB frames with the original per-sequence P2 calibration. The benchmark associates each selected labeled car with the car prediction having the highest 2D overlap, requiring IoU ≥ 0.50.", "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Selected cars matched in 2D | {len(matched)}/{len(records)} |",
    ]
    for key, label, unit in [
        ("iou_3d", "Median 3D IoU", ""),
        ("center_error_m", "Median 3D center error", " m"),
        ("depth_error_m", "Median depth error", " m"),
        ("yaw_error_deg", "Median directed yaw error", "°"),
    ]:
        result = f"{median(row[key] for row in matched):.2f}{unit}" if matched else "Unavailable"
        lines.append(f"| {label} on matches | {result} |")
    lines.append(f"| Median CPU inference | {median(row['inference_ms'] for row in records[1:]):.1f} ms/frame |")
    if matched:
        lines.append(f"| Directed yaw errors above 90° | {sum(row['yaw_error_deg'] > 90 for row in matched)}/{len(matched)} |")
    lines.extend([
        "", "The sample emphasizes cars at least 110 pixels wide with the front, rear and side represented equally. "
        "The detector was trained partly on KITTI. Sequence overlap with its training data is unverified. "
        "These results describe this calibrated dashcam sample. Angled or downward drone imagery remains unvalidated.", "",
        "The JSON records full metric cuboids with eight corners, center, dimensions, yaw, and both face centers. "
        "The yaw error treats front/rear reversal as a large error even when the cuboid overlaps well.", "",
    ])
    if video:
        replay_dir = output / "replay"
        replay_dir.mkdir()
        count = detect_file(ROOT / "data/kitti-demo.mp4", replay_dir,
                            Camera(calibrations[replay[0]["sequence"]]), detector, confidence)
        lines.extend([f"The 24-frame [replay](replay/annotated.mp4) contains {count} per-frame vehicle detections. "
                      "The detector estimates the cuboids independently in each frame.", ""])
    lines.extend([
        f"ONNX SHA-256: {digest(ROOT / 'models/mono3d-yolox.onnx')}", "",
        f"KITTI tracking calibration archive SHA-256: {digest(CALIBRATION_PATH)}", "",
        "[Published model and preprocessing](https://github.com/Owen-Liuyuxuan/ros2_vision_inference) · "
        "[KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) · [CSV](metrics.csv) · [Predictions](predictions.json)", "",
    ])
    (output / "REPORT.md").write_text("\n".join(lines))
    print(output / "REPORT.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--with-video", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("confidence must be between zero and one")
    args.output.mkdir(parents=True)
    evaluate(args.output, args.confidence, args.with_video)


if __name__ == "__main__":
    main()
