"""Local perception models and 2D guidance for an already selected vehicle."""
from dataclasses import asdict, dataclass
import math
import os
import statistics

from .prepare import ROOT

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import cv2
import onnxruntime as ort
import torch
from open_image_models import create_detector
from ultralytics import YOLO

FRONT_PARTS = {"front-bumper": 1., "grille": 1., "headlight": .85}
REAR_PARTS = {"back-bumper": 1., "tail-light": .9, "trunk": .75}


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    confidence: float
    label: str
    track_id: int | None = None

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


def clip_box(box, shape):
    height, width = shape[:2]
    x1, y1, x2, y2 = box
    return (max(0, min(width, math.floor(x1))), max(0, min(height, math.floor(y1))),
            max(0, min(width, math.ceil(x2))), max(0, min(height, math.ceil(y2))))


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.


def end_evidence(parts):
    def evidence(weights):
        candidates = [part for part in parts if part.label in weights]
        if not candidates:
            return 0., None
        best = max(candidates, key=lambda part: part.confidence * weights[part.label])
        score = best.confidence * weights[best.label]
        # Favor a bumper or grille as an aim point. If two lights are detected,
        # their midpoint gives a better aim point than either individual light.
        central = [part for part in candidates if part.label in {"front-bumper", "back-bumper", "grille"}]
        if central:
            return score, max(central, key=lambda part: part.confidence).center
        lights = [part for part in candidates if part.label in {"headlight", "tail-light"}]
        if len(lights) >= 2:
            a, b = sorted(lights, key=lambda part: -part.confidence)[:2]
            if iou(a.box, b.box) < .15:
                return score, tuple(statistics.mean(coords) for coords in zip(a.center, b.center))
        return score, best.center

    front, front_anchor = evidence(FRONT_PARTS)
    rear, rear_anchor = evidence(REAR_PARTS)
    if max(front, rear) < .35:
        view = "unknown"
    elif min(front, rear) >= .32 and abs(front - rear) < .22:
        view = "ambiguous"
    else:
        view = "front" if front > rear else "rear"
    return {"view": view, "front_score": front, "rear_score": rear,
            "front_anchor": front_anchor, "rear_anchor": rear_anchor}


class Inspector:
    def __init__(self, device="cpu"):
        torch.set_num_threads(4)
        cv2.setNumThreads(2)
        self.device = device
        self.parts_model = YOLO(str(ROOT / "models/vehicle-parts.pt"))
        self.car_model = None
        self.plate_model = None

    def cars(self, image, *, track=False):
        if self.car_model is None:
            self.car_model = YOLO(str(ROOT / "models/yolo26s.pt"))
        options = {"classes": [2], "imgsz": 640, "device": self.device, "verbose": False}
        if track:
            result = self.car_model.track(image, persist=True, tracker="bytetrack.yaml", conf=.12, **options)[0]
        else:
            result = self.car_model.predict(image, conf=.30, **options)[0]
        boxes = result.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        return [Detection(clip_box(box, image.shape), confidence, "car", track_id)
                for box, confidence, track_id in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), ids, strict=True)]

    def inspect(self, image, box, *, detect_plate=True, min_width=48):
        x1, y1, x2, y2 = clip_box(box, image.shape)
        crop = image[y1:y2, x1:x2]
        if min(crop.shape[:2]) < 12:
            raise ValueError("Vehicle crop must be at least 12 pixels in each dimension")
        result = self.parts_model.predict(crop, imgsz=640, conf=.24, device=self.device, verbose=False)[0]
        def global_box(local):
            a, b, c, d = clip_box(local, crop.shape)
            return a + x1, b + y1, c + x1, d + y1

        parts = [
            Detection(global_box(box), score, result.names[int(cls)].lower())
            for box, score, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                       result.boxes.cls.tolist(), strict=True)
        ]
        ends = end_evidence(parts)
        plates = []
        if detect_plate:
            if self.plate_model is None:
                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                options.inter_op_num_threads = 1
                self.plate_model = create_detector(
                    ROOT / "models/plate-detector.onnx", backend="yolo_v9", class_labels=["plate"],
                    conf_thresh=.35, providers=["CPUExecutionProvider"], sess_options=options,
                )
            predictions = self.plate_model.predict(crop)
            plates = [Detection(global_box(plate.bounding_box.xyxy), float(plate.confidence), "plate")
                      for plate in predictions if not plate.bounding_box.is_empty]

        view = ends["view"]
        plate = plates[0] if len(plates) == 1 else None
        aim = ends.get(f"{view}_anchor")
        if plate is not None:
            aim = plate.center
        if not detect_plate:
            status = "view_estimate"
        elif view in {"unknown", "ambiguous"}:
            status = "need_clearer_end_view"
        elif plate is None:
            status = "plate_ambiguous" if plates else "plate_not_found"
        elif plate.box[2] - plate.box[0] < min_width:
            status = "plate_too_small"
        else:
            status = "capture_candidate"
        return {**ends, "status": status, "aim_xy": aim,
                "vehicle_box": (x1, y1, x2, y2),
                "parts": [asdict(part) for part in parts],
                "plates": [asdict(item) for item in plates]}
