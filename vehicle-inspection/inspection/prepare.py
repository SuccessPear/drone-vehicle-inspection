"""Fetch the fixed model assets and a small labeled inspection sample."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
from urllib.request import Request, urlopen
from zipfile import ZipFile

import cv2
from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parents[1]
KITTI = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
PARTS = "https://huggingface.co/datasets/liokingo/shapenet-cars-textured-renders/resolve/2b0c477dd1a092eab4f67ece0b109faa45a23dea/weights_realcars/best_yolo11s_seg_realcars.pt"
MIMOS = "https://ojs.bonviewpress.com/index.php/AIA/article/download/421/235/18903"
MODELS = {
    "vehicle-parts.pt": PARTS,
    "yolo26s.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt",
    "plate-detector.onnx": "https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-384-license-plates-end2end.onnx",
}


def download(url, path):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {path.name}", flush=True)
    with urlopen(Request(url, headers={"User-Agent": "vehicle-inspection"}), timeout=120) as response:
        with tmp.open("wb") as file:
            shutil.copyfileobj(response, file)
    tmp.replace(path)
    return path


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def kitti_view(alpha):
    # KITTI local +X points to the front, camera +Z points away from the lens.
    facing = math.sin(alpha)
    return "front" if facing >= .55 else "rear" if facing <= -.55 else "side"


def kitti_labels(path):
    tracks = defaultdict(list)
    with ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            if not member.endswith(".txt"):
                continue
            sequence = Path(member).stem
            for line in archive.read(member).decode().splitlines():
                values = line.split()
                if len(values) < 17 or values[2] != "Car":
                    continue
                frame, track = map(int, values[:2])
                truncated, occluded, alpha = map(float, values[3:6])
                x1, y1, x2, y2 = map(float, values[6:10])
                if truncated >= .25 or occluded != 0 or abs(alpha) > math.pi + .001:
                    continue
                if x2 - x1 < 110 or y2 - y1 < 45:
                    continue
                tracks[sequence, track].append({
                    "sequence": sequence, "frame": frame, "track": track, "box": [x1, y1, x2, y2],
                    "alpha": alpha, "view": kitti_view(alpha),
                })
    return tracks


def select_benchmark(tracks, per_view):
    rng = random.Random(42)
    chosen = []
    for view in ("front", "rear", "side"):
        distinct = [[row for row in track if row["view"] == view] for track in tracks.values()]
        distinct = [track for track in distinct if track]
        rng.shuffle(distinct)
        if len(distinct) < per_view:
            raise ValueError(f"Only {len(distinct)} qualifying {view} tracks")
        chosen.extend(rng.choice(track) for track in distinct[:per_view])
    return chosen


def select_clip(tracks, frames=24):
    choices = []
    for track in tracks.values():
        for start in range(len(track) - frames + 1):
            clip = track[start:start + frames]
            if clip[-1]["frame"] - clip[0]["frame"] != frames - 1:
                continue
            if not all(row["view"] == "rear" for row in clip):
                continue
            # Prefer consistently large, near-center cars with room to the sides.
            if not all(180 < row["box"][0] and row["box"][2] < 1060 for row in clip):
                continue
            choices.append((min(row["box"][2] - row["box"][0] for row in clip), clip))
    return max(choices, key=lambda choice: choice[0])[1]


def cached_frames(rows):
    directory = ROOT / "data/kitti"
    directory.mkdir(parents=True, exist_ok=True)
    for row in rows:
        row["image"] = str((directory / f"{row['sequence']}-{row['frame']:06}.png").relative_to(ROOT))
    missing = {(row["sequence"], row["frame"]): row["image"]
               for row in rows if not (ROOT / row["image"]).exists()}
    if missing:
        with RemoteZip(KITTI + "data_tracking_image_2.zip?vehicle-inspection=1", timeout=35) as archive:
            for (sequence, frame), path in sorted(missing.items()):
                png = archive.read(f"training/image_02/{sequence}/{frame:06}.png")
                (ROOT / path).write_bytes(png)
                print(f"Fetched KITTI {sequence}/{frame:06}", flush=True)
    for row in rows:
        row["sha256"] = digest(ROOT / row["image"])


def save_clip(clip):
    directory = ROOT / "data"
    first = cv2.imread(str(ROOT / clip[0]["image"]))
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(directory / "kitti-demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10., (width, height))
    if not writer.isOpened():
        raise OSError("Could not open demo video writer")
    try:
        for row in clip:
            writer.write(cv2.imread(str(ROOT / row["image"])))
    finally:
        writer.release()
    x1, y1, x2, y2 = clip[0]["box"]
    target = [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height)]
    (directory / "kitti-demo.json").write_text(json.dumps({"target": target, "frames": clip}, indent=2))


def save_mimos():
    import pypdfium2 as pdf

    path = download(MIMOS, ROOT / "data/raw/mimos-paper.pdf")
    with pdf.PdfDocument(path) as document:
        page = document[6]
        figure, = page.get_objects(filter=[pdf.raw.FPDF_PAGEOBJ_IMAGE])
        image = figure.get_bitmap().to_pil().convert("RGB")
        if image.size != (1157, 2109):
            raise ValueError("Unexpected MIMOS figure size")
        # Figure 6(a), omitting the enlarged OCR insets at the right.
        image.crop((5, 5, 955, 632)).save(ROOT / "data/mimos-aerial.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-view", type=int, default=16)
    parser.add_argument("--models-only", action="store_true")
    args = parser.parse_args()
    if args.per_view < 1:
        parser.error("--per-view must be positive")
    for name, url in MODELS.items():
        download(url, ROOT / "models" / name)
    if args.models_only:
        return
    labels = download(KITTI + "data_tracking_label_2.zip", ROOT / "data/raw/kitti-tracking-labels.zip")
    tracks = kitti_labels(labels)
    benchmark = select_benchmark(tracks, args.per_view)
    clip = select_clip(tracks)
    cached_frames(benchmark + clip)
    save_clip(clip)
    save_mimos()
    (ROOT / "data/kitti-eval.json").write_text(json.dumps(benchmark, indent=2))
    print(f"Prepared {len(benchmark)} viewpoint samples and {len(clip)} consecutive demo frames.", flush=True)


if __name__ == "__main__":
    main()
