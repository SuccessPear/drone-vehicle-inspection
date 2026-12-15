"""Detect whole-vehicle cuboids in calibrated images and videos."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2

from .box3d import Camera, FRONT_FACE, REAR_FACE, Mono3D, draw_box

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
COORDINATES = {
    "frame": "rectified camera optical frame",
    "axes": "x right, y down, z forward",
    "position_origin": "cuboid geometric center",
    "length_axis": "vehicle front points along +X at yaw 0",
    "yaw": "radians about camera Y, positive turns +X toward -Z",
    "image_points": "pixels in the rectified output image",
    "front_face_corner_indices": FRONT_FACE,
    "rear_face_corner_indices": REAR_FACE,
}


def annotate(image, boxes, projection):
    painted = image.copy()
    for box in boxes:
        draw_box(painted, box, projection)
    cv2.rectangle(painted, (0, 0), (painted.shape[1], 26), (24, 25, 30), -1)
    cv2.putText(painted, f"3D vehicle boxes: {len(boxes)}   |   orange: front   blue: rear",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, (244, 244, 244), 1, cv2.LINE_AA)
    return painted


def inspect_frame(image, camera, detector, confidence):
    rectified = camera.rectify(image)
    started = perf_counter()
    boxes = detector.predict(rectified, camera.projection, confidence)
    result = {"vehicles": [box.as_result(camera.projection) for box in boxes],
              "inference_ms": (perf_counter() - started) * 1000}
    return annotate(rectified, boxes, camera.projection), result


def detect_file(source, output, camera, detector, confidence):
    metadata = {"coordinate_system": COORDINATES, "projection_3x4": camera.projection.tolist(),
                "score_threshold": confidence}
    if source.suffix.lower() in IMAGE_EXTENSIONS:
        image = cv2.imread(str(source))
        if image is None:
            raise ValueError(f"Could not read {source}")
        overlay, result = inspect_frame(image, camera, detector, confidence)
        if not cv2.imwrite(str(output / "annotated.jpg"), overlay):
            raise OSError("Could not save annotated image")
        (output / "boxes3d.json").write_text(json.dumps({**metadata, **result}, indent=2))
        return len(result["vehicles"])

    capture = cv2.VideoCapture(str(source))
    writer = None
    count = 0
    try:
        success, image = capture.read()
        if not success:
            raise ValueError(f"Could not read a frame from {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not 0 < fps < 1000:
            fps = 10.
        height, width = image.shape[:2]
        writer = cv2.VideoWriter(str(output / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise OSError("Could not open annotated video writer")
        (output / "coordinates.json").write_text(json.dumps(metadata, indent=2))
        with (output / "boxes3d.jsonl").open("w") as predictions:
            frame = 0
            while success:
                overlay, result = inspect_frame(image, camera, detector, confidence)
                writer.write(overlay)
                predictions.write(json.dumps({"frame": frame, **result}) + "\n")
                count += len(result["vehicles"])
                frame += 1
                success, image = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--calibration", type=Path, required=True, help="JSON camera intrinsics or KITTI P2 calibration text")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=.25)
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error("source must be an existing image or video")
    if not 0 <= args.confidence <= 1:
        parser.error("confidence must be between zero and one")
    camera = Camera.from_file(args.calibration)
    detector = Mono3D()
    args.output.mkdir(parents=True)
    count = detect_file(args.source, args.output, camera, detector, args.confidence)
    print(f"Saved {count} vehicle cuboids to {args.output}")


if __name__ == "__main__":
    main()
