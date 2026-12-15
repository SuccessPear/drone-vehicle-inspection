"""Camera calibration, geometry and MonoFlex vehicle cuboids."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import onnxruntime as ort

from .prepare import KITTI, ROOT, download

MODEL_URL = "https://github.com/Owen-Liuyuxuan/ros2_vision_inference/releases/download/v1.0/mono3d_yolox_576_768.onnx"
MODEL_PATH = ROOT / "models/mono3d-yolox.onnx"
CALIBRATION_URL = KITTI + "data_tracking_calib.zip"
CALIBRATION_PATH = ROOT / "data/raw/kitti-tracking-calib.zip"
CATEGORIES = ("car", "truck", "bus", "trailer", "construction_vehicle")
FRONT_FACE = (0, 1, 5, 4)
REAR_FACE = (2, 3, 7, 6)
EDGES = tuple(
    [(i, (i + 1) % 4) for i in range(4)]
    + [(i + 4, (i + 1) % 4 + 4) for i in range(4)]
    + [(i, i + 4) for i in range(4)]
)


def validate_projection(raw):
    projection = np.asarray(raw, dtype=np.float32)
    if projection.shape != (3, 4) or not np.isfinite(projection).all():
        raise ValueError("Camera projection must be a finite 3x4 array")
    if projection[0, 0] <= 0 or projection[1, 1] <= 0 or not np.allclose(projection[2, :3], [0, 0, 1]):
        raise ValueError("Expected a rectified pinhole projection with positive focal lengths")
    if not np.allclose([projection[0, 1], projection[1, 0]], [0, 0], atol=1e-5):
        raise ValueError("This detector expects a rectified projection without skew")
    return projection


def parse_kitti_calibration(text):
    for line in text.splitlines():
        key, delimiter, values = line.partition(":")
        if delimiter and key.strip() == "P2":
            return validate_projection(np.array([float(value) for value in values.split()]).reshape(3, 4))
    raise ValueError("KITTI calibration has no P2 camera projection")


def kitti_calibrations(sequences):
    download(CALIBRATION_URL, CALIBRATION_PATH)
    with ZipFile(CALIBRATION_PATH) as archive:
        return {
            sequence: parse_kitti_calibration(archive.read(f"training/calib/{sequence}.txt").decode())
            for sequence in sorted(set(sequences))
        }


@dataclass(frozen=True)
class Camera:
    projection: np.ndarray
    image_size: tuple[int, int] | None = None
    distortion: np.ndarray | None = None

    @classmethod
    def from_file(cls, path):
        text = Path(path).read_text()
        if Path(path).suffix.lower() != ".json":
            return cls(parse_kitti_calibration(text))
        config = json.loads(text)
        width = config["width"]
        height = config["height"]
        if type(width) is not int or type(height) is not int or min(width, height) < 1:
            raise ValueError("Calibration width and height must be positive integers")
        intrinsic = np.asarray(config["camera_matrix"], dtype=np.float32)
        if intrinsic.shape != (3, 3):
            raise ValueError("camera_matrix must be 3x3")
        projection = validate_projection(np.column_stack((intrinsic, np.zeros(3))))
        distortion = config.get("distortion_coefficients")
        if distortion is not None:
            distortion = np.asarray(distortion, dtype=np.float32)
            if distortion.ndim != 1 or len(distortion) not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all():
                raise ValueError("Expected 4, 5, 8, 12 or 14 finite OpenCV pinhole distortion coefficients")
        return cls(projection, (width, height), distortion)

    def rectify(self, image):
        if self.image_size is not None and (image.shape[1], image.shape[0]) != self.image_size:
            raise ValueError(f"Calibration is for {self.image_size}, got {(image.shape[1], image.shape[0])}")
        if self.distortion is None or not self.distortion.any():
            return image
        intrinsic = self.projection[:, :3]
        return cv2.undistort(image, intrinsic, self.distortion)


def yaw_error_deg(yaw, reference):
    return abs(math.degrees(math.atan2(math.sin(yaw - reference), math.cos(yaw - reference))))


@dataclass(frozen=True)
class VehicleBox:
    label: str
    score: float
    image_box: tuple[float, float, float, float]
    center: tuple[float, float, float]
    dimensions_lwh: tuple[float, float, float]
    yaw: float

    @property
    def heading(self):
        return np.array([math.cos(self.yaw), 0., -math.sin(self.yaw)])

    def corners(self):
        length, width, height = self.dimensions_lwh
        relative = np.array([
            [length, height, width], [length, height, -width],
            [-length, height, -width], [-length, height, width],
            [length, -height, width], [length, -height, -width],
            [-length, -height, -width], [-length, -height, width],
        ]) * .5
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return relative @ rotation.T + self.center

    def as_result(self, projection):
        heading = self.heading
        front = np.asarray(self.center) + heading * self.dimensions_lwh[0] / 2
        rear = np.asarray(self.center) - heading * self.dimensions_lwh[0] / 2
        projected = project(self.corners(), projection)
        ends = project(np.stack([front, rear]), projection)
        return {
            "label": self.label, "score": self.score, "box_2d_xyxy": self.image_box,
            "center_xyz_m": self.center, "dimensions_lwh_m": self.dimensions_lwh,
            "yaw_y_rad": self.yaw, "front_heading_xyz": heading.tolist(),
            "front_face_center_xyz_m": front.tolist(), "rear_face_center_xyz_m": rear.tolist(),
            "corners_xyz_m": self.corners().tolist(),
            "corners_uv_px": None if projected is None else projected.tolist(),
            "front_face_center_uv_px": None if ends is None else ends[0].tolist(),
            "rear_face_center_uv_px": None if ends is None else ends[1].tolist(),
        }


def project(points, projection):
    homogeneous = np.column_stack((points, np.ones(len(points))))
    pixels = homogeneous @ projection.T
    if np.any(pixels[:, 2] <= 0.05):
        return None
    return pixels[:, :2] / pixels[:, 2:3]


def volume_iou(a, b):
    # The cars are upright in the camera model. Intersect their X/Z footprints
    # and then multiply by the vertical overlap of the two cuboids.
    corners_a, corners_b = a.corners(), b.corners()
    footprint_a = cv2.convexHull(corners_a[:4, [0, 2]].astype(np.float32))
    footprint_b = cv2.convexHull(corners_b[:4, [0, 2]].astype(np.float32))
    area = max(0., cv2.intersectConvexConvex(footprint_a, footprint_b)[0])
    vertical = max(0., min(corners_a[:, 1].max(), corners_b[:, 1].max())
                   - max(corners_a[:, 1].min(), corners_b[:, 1].min()))
    intersection = min(area * vertical, math.prod(a.dimensions_lwh), math.prod(b.dimensions_lwh))
    union = math.prod(a.dimensions_lwh) + math.prod(b.dimensions_lwh) - intersection
    return intersection / union


class Mono3D:
    def __init__(self, model_path=MODEL_PATH, threads=4):
        if model_path == MODEL_PATH:
            download(MODEL_URL, model_path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        _, _, self.height, self.width = self.session.get_inputs()[0].shape
        if (self.height, self.width) != (576, 768):
            raise ValueError("Expected the published 576x768 YOLOX MonoFlex export")
        self.mean = np.array([.485, .456, .406], dtype=np.float32)
        self.std = np.array([.229, .224, .225], dtype=np.float32)

    def predict(self, image, projection, confidence=.25):
        height, width = image.shape[:2]
        scale = min(self.height / height, self.width / width)
        resized_width, resized_height = max(1, int(width * scale)), max(1, int(height * scale))
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        canvas[:resized_height, :resized_width] = cv2.resize(image_rgb, (resized_width, resized_height))
        normalized = (canvas.astype(np.float32) / 255 - self.mean) / self.std
        # Keep camera coordinates unchanged when resampling the image.
        scale_x, scale_y = resized_width / width, resized_height / height
        adjusted = np.asarray(projection, dtype=np.float32).copy()
        adjusted[0] *= scale_x
        adjusted[1] *= scale_y
        scores, rows, class_ids = self.session.run(["scores", "bboxes", "cls_indexes"], {
            "image": np.ascontiguousarray(normalized.transpose(2, 0, 1)[None]),
            "P2": adjusted[None],
        })
        boxes = []
        for score, row, class_id in zip(scores, rows, class_ids, strict=True):
            if not 0 <= class_id < len(CATEGORIES) or not np.isfinite(score) or score < confidence:
                continue
            if not np.isfinite(row).all():
                continue
            x1, y1, x2, y2, x, y, z, w, h, length, _alpha, yaw = map(float, row)
            box = (max(0., x1 / scale_x), max(0., y1 / scale_y),
                   min(width, x2 / scale_x), min(height, y2 / scale_y))
            if box[2] <= box[0] or box[3] <= box[1] or min(w, h, length, z) <= 0:
                continue
            boxes.append(VehicleBox(CATEGORIES[class_id], float(score), box, (x, y, z), (length, w, h), yaw))
        return sorted(boxes, key=lambda item: -item.score)


def draw_box(image, box, projection, *, reference=False):
    pixels = project(box.corners(), projection)
    if pixels is None:
        return
    points = [tuple(point) for point in np.rint(pixels).astype(int)]
    wire = (150, 150, 150) if reference else (230, 190, 20)
    for a, b in EDGES:
        cv2.line(image, points[a], points[b], wire, 1 if reference else 2, cv2.LINE_AA)
    if reference:
        return
    for face, color in [(FRONT_FACE, (30, 155, 255)), (REAR_FACE, (240, 105, 80))]:
        polygon = np.array([points[index] for index in face], dtype=np.int32)
        cv2.polylines(image, [polygon], True, color, 2, cv2.LINE_AA)
    label = f"{box.label} {box.score:.2f} | Z {box.center[2]:.1f}m"
    x = max(2, int(box.image_box[0]))
    y = max(16, int(box.image_box[1]) - 6)
    cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .51, wire, 1, cv2.LINE_AA)
