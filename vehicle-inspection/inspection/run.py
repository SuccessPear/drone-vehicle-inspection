"""Inspect a selected car in an image or a recorded inspection sequence."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import cv2

from .perception import FRONT_PARTS, REAR_PARTS, Inspector, iou


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def pick_target(cars, point, shape):
    if point is None:
        return cars[0] if len(cars) == 1 else None
    x, y = point[0] * shape[1], point[1] * shape[0]
    matches = [car for car in cars if car.box[0] <= x <= car.box[2] and car.box[1] <= y <= car.box[3]]
    return matches[0] if len(matches) == 1 else None


def draw(image, result, cars=()):
    overlay = image.copy()
    for car in cars:
        x1, y1, x2, y2 = car.box
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (100, 100, 100), 1)
    box = result.get("vehicle_box")
    if box:
        x1, y1, x2, y2 = box
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (240, 205, 25), 2)
    for part in result.get("parts", []):
        label = part["label"]
        if label not in FRONT_PARTS and label not in REAR_PARTS:
            continue
        color = (10, 195, 255) if label in FRONT_PARTS else (220, 55, 235)
        x1, y1, x2, y2 = part["box"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        cv2.putText(overlay, label, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, .40, color, 1, cv2.LINE_AA)
    for plate in result.get("plates", []):
        x1, y1, x2, y2 = plate["box"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (50, 240, 65), 2)
    if result.get("aim_xy") is not None:
        center = tuple(round(value) for value in result["aim_xy"])
        cv2.drawMarker(overlay, center, (255, 255, 255), cv2.MARKER_CROSS, 15, 2)
    title = f"{result.get('view', 'unknown')} | {result['status']}"
    if result.get("track_id") is not None:
        title += f" | track {result['track_id']}"
    if result.get("reference_view") is not None:
        title += f" | reference {result['reference_view']}"
    cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 27), (25, 26, 29), -1)
    cv2.putText(overlay, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .49, (245, 245, 245), 1, cv2.LINE_AA)
    return overlay


def inspect_image(model, image, point, output, min_width):
    cars = model.cars(image)
    target = pick_target(cars, point, image.shape)
    result = (model.inspect(image, target.box, min_width=min_width) if target is not None else
              {"status": "select_vehicle" if cars else "vehicle_not_found", "view": "unknown"})
    result["vehicles"] = [asdict(car) for car in cars]
    save_image(output / "annotated.jpg", draw(image, result, cars))
    if result["status"] == "capture_candidate":
        save_plate(output / "plate-candidate.png", image, result["plates"][0]["box"])
    (output / "result.json").write_text(json.dumps(result, indent=2))
    return result


def save_plate(path, image, box):
    x1, y1, x2, y2 = box
    save_image(path, image[y1:y2, x1:x2])


def video_frames(cap):
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield frame


def inspect_video(model, path, point, output, min_width, stable_frames):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.
    frames = video_frames(cap)
    writer = None
    target_id = None
    candidate_run = 0
    previous_key = None
    best = {}
    results = []
    try:
        for frame_index, image in enumerate(frames):
            start = perf_counter()
            if writer is None:
                height, width = image.shape[:2]
                writer = cv2.VideoWriter(str(output / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (width, height))
                if not writer.isOpened():
                    raise OSError("Could not create output video")
            cars = model.cars(image, track=True)
            if frame_index == 0:
                selection = pick_target([car for car in cars if car.track_id is not None], point, image.shape)
                target_id = selection.track_id if selection else None
            target = next((car for car in cars if target_id is not None and car.track_id == target_id), None)
            if target is None:
                result = {"status": "select_vehicle_on_first_frame" if target_id is None else "target_lost",
                          "view": "unknown", "track_id": target_id}
                candidate_run = 0
                previous_key = None
            else:
                result = model.inspect(image, target.box, min_width=min_width)
                result["track_id"] = target_id
                key = (target_id, result["view"]) if result["status"] == "capture_candidate" else None
                candidate_run = candidate_run + 1 if key is not None and key == previous_key else int(key is not None)
                previous_key = key
                if key is not None:
                    if candidate_run >= stable_frames:
                        result["status"] = "capture_ready"
                        box = result["plates"][0]["box"]
                        width = box[2] - box[0]
                        if width > best.get(key[1], {}).get("width", 0):
                            filename = f"best-{key[1]}-plate.png"
                            save_plate(output / filename, image, box)
                            best[key[1]] = {"file": filename, "frame": frame_index, "width": width}
                    else:
                        result["status"] = "waiting_for_stable_view"
            result["frame"] = frame_index
            result["candidate_frames"] = candidate_run
            result["perception_ms"] = (perf_counter() - start) * 1000
            writer.write(draw(image, result, cars))
            results.append(result)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if not results:
        raise ValueError("Video contains no readable frames")
    (output / "frames.json").write_text(json.dumps(results, indent=2))
    (output / "summary.json").write_text(json.dumps({"frames": len(results), "track_id": target_id,
                                                     "best_plates": best}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--target", type=float, nargs=2, metavar=("X", "Y"),
                        help="Normalized point inside the intended car on the first frame")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--minimum-plate-width", type=int, default=48)
    parser.add_argument("--stable-frames", type=int, default=3)
    args = parser.parse_args()
    if args.target is not None and not all(0 <= coordinate <= 1 for coordinate in args.target):
        parser.error("--target coordinates must lie between 0 and 1")
    if args.minimum_plate_width < 1 or args.stable_frames < 1:
        parser.error("Size and stability thresholds must be positive")
    if not args.source.is_file():
        parser.error("source must be an existing file")
    args.output.mkdir(parents=True)
    model = Inspector(args.device)
    if args.source.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        image = cv2.imread(str(args.source))
        if image is None:
            raise ValueError("Unreadable source image")
        result = inspect_image(model, image, args.target, args.output, args.minimum_plate_width)
        print(result["status"])
    else:
        inspect_video(model, args.source, args.target, args.output, args.minimum_plate_width, args.stable_frames)
    print(args.output)


if __name__ == "__main__":
    main()
