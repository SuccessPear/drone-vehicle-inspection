"""Prepare public plate crops and paired simulated capture degradations."""
import argparse
import csv
from hashlib import file_digest
from io import BytesIO, StringIO
import json
from pathlib import Path
import random
from urllib.request import Request, urlopen
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OPENALPR_PIN = "9790ed20d475be1e940a7e2a3f492a97c2ebed9b"
OPENALPR_URL = f"https://codeload.github.com/openalpr/benchmarks/zip/{OPENALPR_PIN}"
VIETNAM_URL = "https://www.kaggle.com/api/v1/datasets/download/wirqhuy/vietnamese-license-plate-ocr"
PAPER_URL = "https://ojs.bonviewpress.com/index.php/AIA/article/download/421/235/18903"


def sha256(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def download(url, path, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Downloading {url}", flush=True)
        partial = path.with_suffix(path.suffix + ".part")
        request = Request(url, headers={"User-Agent": "plate-ocr-benchmark/1.0"})
        with urlopen(request, timeout=120) as response, partial.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if expected and sha256(partial) != expected:
            raise ValueError(f"Download checksum differs for {path}")
        partial.replace(path)
    if expected and sha256(path) != expected:
        raise ValueError(f"Archive checksum differs for {path}")
    return path


def normalized(text):
    return "".join(char for char in text.upper() if char.isalnum())


def prepare_crops(name, archive, candidates, limit, seed):
    rng = random.Random(seed)
    candidates = list(candidates)
    rng.shuffle(candidates)
    records = []
    seen = set()
    directory = ROOT / "data" / name
    directory.mkdir(parents=True, exist_ok=True)
    for image_member, transcription in candidates:
        reference = normalized(transcription)
        if not reference or reference in seen:
            continue
        with Image.open(BytesIO(archive.read(image_member))) as source:
            image = source.convert("RGB")
        seen.add(reference)
        identifier = f"{name}-{len(records):04d}"
        path = directory / f"{identifier}.png"
        image.save(path)
        records.append({
            "id": identifier, "image": str(path.relative_to(ROOT)), "reference": transcription,
            "width": image.width, "height": image.height, "source_member": image_member,
            "sha256": sha256(path),
        })
        if len(records) == limit:
            break
    if not records:
        raise ValueError(f"No usable crops for {name}")
    return records


def load_openalpr(seed, limit):
    archive_path = download(OPENALPR_URL, ROOT / "data/raw/openalpr.zip",
                            "0203da859119d0397b25674d59eeacb0be83bef5baa9c2e96e435e57374ac332")
    prefix = f"benchmarks-{OPENALPR_PIN}/seg_and_ocr/"
    with ZipFile(archive_path) as archive:
        rows = csv.reader(StringIO(archive.read(prefix + "groundtruth.csv").decode("utf-8-sig")))
        candidates = [(prefix + "usimages/" + name, text) for name, _, text in rows]
        return prepare_crops("openalpr-us", archive, candidates, limit, seed)


def load_vietnam(seed, limit):
    archive_path = download(VIETNAM_URL, ROOT / "data/raw/vietnamese.zip",
                            "eb3661f23e051af4e632ec7bfcec3daad534e0a353c16c0888dc9dfe84c814a8")
    prefix = "lp_ocr_dataset_vi/"
    with ZipFile(archive_path) as archive:
        lines = archive.read(prefix + "labels/val.txt").decode("utf-8-sig").splitlines()
        candidates = []
        for line in lines:
            if not line.strip():
                continue
            image, text = line.split("\t", 1)
            if Path(image).name.startswith("car_"):
                candidates.append((prefix + image, text))
        return prepare_crops("vietnam-car", archive, candidates, limit, seed)


def simulate(image, hard, rng):
    """Tilt and foreshorten a crop, then downsample, blur and JPEG encode."""
    height, width = image.shape[:2]
    out_width = max(1, min(width, 40 if hard else 72))
    scale = out_width / width
    out_height = max(8, min(height, round(height * scale * (.73 if hard else .88))))
    if min(height, width) < 2:
        raise ValueError("Perspective warping requires a nontrivial source image")
    # y coordinates differ across the sides, simulating an oblique view.
    direction = rng.choice((-1, 1))
    inset = .15 if hard else .07
    slope = direction * (.17 if hard else .08)
    src = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    normalized_corners = np.float32([
        [inset, .11 - slope / 2], [.98 - inset / 2, .11 + slope / 2],
        [.99, .88 - slope / 2], [.02, .88 + slope / 2],
    ])
    # Warp above target resolution and use area downsampling for pixel integration.
    # Cap the intermediate size at source scale except for tiny inputs.
    work_width = max(out_width, min(width, out_width * 4))
    work_height = max(out_height, min(height, out_height * 4))
    dst = normalized_corners * np.float32([work_width - 1, work_height - 1])
    transform = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, transform, (work_width, work_height),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    small = cv2.resize(warped, (out_width, out_height), interpolation=cv2.INTER_AREA)
    length = 3 if hard else 2
    motion = np.ones((1, length), dtype=np.float32) / length
    blurred = cv2.filter2D(small, -1, motion)
    ok, encoded = cv2.imencode(".jpg", blurred, [cv2.IMWRITE_JPEG_QUALITY, 56 if hard else 76])
    if not ok:
        raise OSError("JPEG encoding failed")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def add_conditions(records, seed):
    all_records = []
    for row in records:
        all_records.append({**row, "condition": "native"})
        image = cv2.imread(str(ROOT / row["image"]))
        for condition, hard in (("sim-moderate", False), ("sim-severe", True)):
            rng = random.Random(f"{seed}:{row['id']}:{condition}")
            degraded = simulate(image, hard, rng)
            path = (ROOT / row["image"]).with_name(f"{row['id']}-{condition}.png")
            if not cv2.imwrite(str(path), degraded):
                raise OSError(f"Could not write {path}")
            height, width = degraded.shape[:2]
            all_records.append({**row, "condition": condition, "image": str(path.relative_to(ROOT)),
                                "sha256": sha256(path), "width": width, "height": height})
    return all_records


# Native-pixel crops from the scenes in Fig. 6(a–c), excluding its enlarged insets.
MIMOS_CROPS = {
    "a-white": (710, 465, 771, 482),
    "a-black": (537, 357, 576, 371),
    "a-red": (268, 444, 322, 458),
    "b-black": (1008, 1195, 1079, 1215),
    "b-white": (728, 1104, 767, 1120),
    "c-white": (744, 1649, 818, 1669),
    "c-black": (467, 1615, 522, 1635),
    "c-red": (106, 1673, 196, 1696),
}


def prepare_mimos():
    import pypdfium2 as pdfium

    paper = download(PAPER_URL, ROOT / "data/raw/mimos-paper.pdf",
                     "a6d4ad3876befa949dc0a8ef523a75932f74990a97faa293fe72e46a11bac9a3")
    directory = ROOT / "data/mimos-figure"
    directory.mkdir(parents=True, exist_ok=True)
    with pdfium.PdfDocument(paper) as doc:
        page = doc[6]
        figure, = page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE])
        bitmap = figure.get_bitmap()
        image = bitmap.to_pil().convert("RGB")
        bitmap.close()
        page.close()
    if image.size != (1157, 2109):
        raise ValueError("Unexpected figure dimensions")
    records = []
    for name, box in MIMOS_CROPS.items():
        identifier = f"mimos-{name}"
        crop = image.crop(box)
        path = directory / f"{identifier}.png"
        crop.save(path)
        records.append({"id": identifier, "image": str(path.relative_to(ROOT)), "reference": None,
                        "condition": "published-aerial", "width": crop.width, "height": crop.height,
                        "figure": "6", "figure_crop_xyxy": list(box), "sha256": sha256(path)})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=128, help="Maximum unique native plates per scored source")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    datasets = [
        {"name": "openalpr-us", "source": "https://github.com/openalpr/benchmarks/tree/master/seg_and_ocr",
         "sampling": f"Seed {args.seed}. Unique plate texts from the published US segmentation and OCR benchmark.",
         "records": add_conditions(load_openalpr(args.seed, args.limit), args.seed)},
        {"name": "vietnam-car", "source": "https://www.kaggle.com/datasets/wirqhuy/vietnamese-license-plate-ocr",
         "sampling": f"Seed {args.seed}. Unique car_ crops from the supplied validation split.",
         "records": add_conditions(load_vietnam(args.seed, args.limit), args.seed)},
        {"name": "mimos-figure", "source": PAPER_URL,
         "sampling": "Eight crops from Figure 6 of Mokayed et al., License Plate Number Detection in Drone Images. Some vehicles recur across panels. Reference transcripts were unavailable for these crops.",
         "records": prepare_mimos()},
    ]
    manifest = ROOT / "data/manifest.json"
    staging = manifest.with_suffix(".json.tmp")
    staging.write_text(json.dumps(datasets, indent=2, ensure_ascii=False), encoding="utf-8")
    staging.replace(manifest)
    for dataset in datasets:
        print(f"{dataset['name']}: {len(dataset['records'])} inputs", flush=True)


if __name__ == "__main__":
    main()
