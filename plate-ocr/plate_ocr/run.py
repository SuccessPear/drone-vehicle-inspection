"""Run plate OCR, calculate accuracy and save annotated comparison images."""
import argparse
from collections import defaultdict
import csv
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .models import MODELS
from .prepare import ROOT, normalized, sha256


def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for index, expected in enumerate(reference, start=1):
        current = [index]
        for column, actual in enumerate(prediction, start=1):
            current.append(min(previous[column] + 1, current[-1] + 1,
                               previous[column - 1] + (expected != actual)))
        previous = current
    return previous[-1]


def evaluate(model_name, predict, datasets):
    results = []
    warmed_up = False
    for dataset in datasets:
        for row in dataset["records"]:
            image = cv2.imread(str(ROOT / row["image"]))
            if image is None:
                raise ValueError(f"Unreadable image {row['image']}")
            if not warmed_up:
                for _ in range(3):
                    predict(image)
                warmed_up = True
            start = perf_counter()
            prediction, confidence = predict(image)
            elapsed = (perf_counter() - start) * 1000
            raw_reference = row["reference"]
            reference = None if raw_reference is None else normalized(raw_reference)
            observed = normalized(prediction)
            results.append({
                "dataset": dataset["name"], "condition": row["condition"], "model": model_name,
                "id": row["id"], "image": row["image"], "width": row["width"], "height": row["height"],
                "reference": reference, "raw_reference": raw_reference,
                "prediction": observed, "raw_prediction": prediction, "confidence": confidence,
                "exact": None if reference is None else reference == observed,
                "edit_distance": None if reference is None else edit_distance(reference, observed),
                "milliseconds": elapsed,
            })
    return results


def group_metrics(predictions):
    groups = defaultdict(list)
    for row in predictions:
        groups[row["dataset"], row["condition"], row["model"]].append(row)
    metrics = []
    for (dataset, condition, model), rows in groups.items():
        scored = [row for row in rows if row["reference"] is not None]
        total = len(scored)
        correct = sum(row["exact"] for row in scored)
        latencies = [row["milliseconds"] for row in rows]
        metrics.append({
            "dataset": dataset, "condition": condition, "model": model, "inputs": len(rows),
            "scored": total, "correct": correct if total else None,
            "exact_accuracy": correct / total if total else None,
            "cer": (sum(row["edit_distance"] for row in scored) /
                    sum(len(row["reference"]) for row in scored)) if total else None,
            "blank_rate": sum(not row["prediction"] for row in rows) / len(rows),
            "median_ms": float(np.median(latencies)), "p95_ms": float(np.quantile(latencies, .95)),
        })
    return metrics


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_comparisons(output, datasets, predictions):
    by_input = defaultdict(list)
    for prediction in predictions:
        key = prediction["id"], prediction["condition"]
        by_input[key].append(prediction)

    files = []
    for dataset in datasets:
        conditions = defaultdict(list)
        for row in dataset["records"]:
            if len(conditions[row["condition"]]) < 8:
                conditions[row["condition"]].append(row)
        for condition, examples in conditions.items():
            path = output / f"{dataset['name']}-{condition}.png"
            width, row_height, header_height = 1120, 105, 64
            sheet = Image.new("RGB", (width, header_height + row_height * len(examples)), "#f7f9fc")
            draw = ImageDraw.Draw(sheet)
            title = f"{dataset['name']}  /  {condition}"
            draw.text((18, 10), title, fill="#1c2b3d", font_size=23)
            legend = "Green = exact match   Red = mismatch   Blue = prediction without a reference"
            draw.text((18, 41), legend, fill="#304458", font_size=14)
            for index, example in enumerate(examples):
                y = header_height + index * row_height
                draw.rectangle((0, y, width, y + row_height - 1), fill="white" if index % 2 else "#eef2f7")
                with Image.open(ROOT / example["image"]) as crop:
                    factor = min(300 / crop.width, 76 / crop.height)
                    size = (max(1, int(crop.width * factor)), max(1, int(crop.height * factor)))
                    enlarged = crop.convert("RGB").resize(size, Image.Resampling.NEAREST)
                    sheet.paste(enlarged, (18, y + 20))
                draw.text((18, y + 3), f"{example['width']} × {example['height']} px   {example['id']}",
                          fill="#304458", font_size=12)
                draw.text((335, y + 10), "Reference", fill="#304458", font_size=13)
                reference = example["reference"]
                draw.text((335, y + 35), normalized(reference) if reference else "Unavailable",
                          fill="#1c2b3d", font_size=20)
                for column, prediction in enumerate(by_input[example["id"], condition]):
                    x = 535 + column * 190
                    exact = prediction["exact"]
                    color = "#214e82" if exact is None else "#086444" if exact else "#aa2229"
                    draw.text((x, y + 10), prediction["model"], fill="#304458", font_size=13)
                    shown = prediction["prediction"] or "(blank)"
                    draw.text((x, y + 35), shown if len(shown) <= 14 else shown[:11] + "…",
                              fill=color, font_size=20)
            sheet.save(path)
            files.append(path.name)
    return files


def save_report(output, datasets, metrics, images):
    def percent(value):
        return "—" if value is None else f"{value:.1%}"

    lines = [
        "# Plate OCR benchmark", "",
        "All three models received identical plate crops. This benchmark measures recognition "
        "after localization. The scored images come from public labeled ground-camera datasets. "
        "Simulated conditions change the crop pixels while preserving the reference text. "
        "Published MIMOS drone images have qualitative outputs only.", "",
        "| Dataset | Condition | Model | Inputs | Correct | Exact plate | CER | Blank | Median ms | P95 ms |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    condition_order = {"native": 0, "sim-moderate": 1, "sim-severe": 2, "published-aerial": 3}
    for row in sorted(metrics, key=lambda m: (m["dataset"], condition_order[m["condition"]], m["model"])):
        correct = "—" if row["correct"] is None else str(row["correct"])
        lines.append(
            f"| {row['dataset']} | {row['condition']} | {row['model']} | {row['inputs']} | {correct} | "
            f"{percent(row['exact_accuracy'])} | {percent(row['cer'])} | {percent(row['blank_rate'])} | "
            f"{row['median_ms']:.2f} | {row['p95_ms']:.2f} |"
        )
    lines.extend([
        "", "## How scores were measured", "",
        "- Exact plate accuracy requires every character to match after uppercasing and removing "
        "separators. Letters and digits such as O and 0 remain distinct. Blank and partial outputs count as errors.",
        "- Character error rate (CER) is total Levenshtein edits divided by total reference characters. "
        "Insertions count and can push CER above 100%.",
        "- Moderate simulation limits crop width to 72 pixels and adds tilt, foreshortening, two-pixel horizontal "
        "blur and JPEG compression. Severe uses 40 pixels and stronger distortion, blur and compression. "
        "Smaller source widths are preserved. The two simulated conditions reuse the native plate identities.",
        "- Timing covers one crop per call on CPU after three warm-up calls per model. Each uses two ONNX Runtime "
        "inference threads. Reading images, preparing simulated inputs and scoring are outside the timer. "
        "PP-OCR timing includes text-line detection inside the supplied crop.",
        "- The public checkpoint training corpora cannot be fully audited for image overlap. "
        "These are exploratory sample scores. Deployment accuracy requires labeled footage from the target drone.",
        "", "## Sources", "",
    ])
    for dataset in datasets:
        lines.append(f"- [{dataset['name']}]({dataset['source']}). {dataset['sampling']}")
    lines.extend([
        "- [FastPlateOCR checkpoints](https://github.com/ankandrew/fast-plate-ocr) for CCT-S v2 Global and MobileViT v2 Global.",
        "- [RapidOCR](https://github.com/RapidAI/RapidOCR) runs PP-OCRv5 Mobile with Latin recognition. "
        "It selects tall text lines in reading order to reduce decorative text and tries single-line recognition if it finds no text regions.",
        "", "## Result images", "",
    ])
    lines.extend(f"- [{filename.removesuffix('.png')}]({filename})" for filename in images)
    lines.extend(["", "Each sheet shows the input crop, its original pixel size, and all model predictions. "
                  "Sample selection uses the first eight records in manifest order, independent of model results.",
                  "", "Per-input predictions, normalized text and latency are saved in [predictions.csv](predictions.csv). "
                  "The metric table is also available as [metrics.csv](metrics.csv).", ""])
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifest.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/benchmark")
    args = parser.parse_args()
    datasets = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not datasets or not all(dataset["records"] for dataset in datasets):
        raise ValueError("Each dataset must have at least one crop")
    for dataset in datasets:
        for row in dataset["records"]:
            path = ROOT / row["image"]
            if sha256(path) != row["sha256"]:
                raise ValueError(f"Unexpected image checksum: {path}")
            if row["reference"] is not None and not normalized(row["reference"]):
                raise ValueError(f"Empty reference for {row['id']}")
    args.output.mkdir(parents=True)
    cv2.setNumThreads(2)
    predictions = []
    for model_name, load_model in MODELS.items():
        print(f"Running {model_name}", flush=True)
        predict = load_model()
        predictions.extend(evaluate(model_name, predict, datasets))
        save_csv(args.output / "predictions.csv", predictions)
        del predict

    metrics = group_metrics(predictions)
    save_csv(args.output / "metrics.csv", metrics)
    files = save_comparisons(args.output, datasets, predictions)
    save_report(args.output, datasets, metrics, files)
    provenance = {"python": platform.python_version(),
                  "packages": {name: version(name) for name in ("fast-plate-ocr", "rapidocr", "onnxruntime", "opencv-python-headless")},
                  "device": "CPU", "manifest_sha256": sha256(args.manifest),
                  "checkpoints_sha256": {str(path.relative_to(ROOT)): sha256(path)
                                         for path in sorted((ROOT / "models").rglob("*.onnx"))},
                  "metrics": metrics}
    (args.output / "summary.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(args.output / "REPORT.md", flush=True)


if __name__ == "__main__":
    main()
