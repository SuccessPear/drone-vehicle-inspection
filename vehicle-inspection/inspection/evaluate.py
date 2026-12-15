"""Evaluate end-view estimates on fixed KITTI vehicle crops and score demo tracking."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2

from .perception import Inspector, iou
from .prepare import ROOT, digest
from .run import draw, save_image


def score(output, manifest):
    model = Inspector()
    records = json.loads(manifest.read_text())
    predictions = []
    examples = Counter()
    for row in records:
        path = ROOT / row["image"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"Image bytes differ from manifest: {path}")
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Unreadable image: {path}")
        started = perf_counter()
        estimate = model.inspect(image, row["box"], detect_plate=False)
        elapsed = (perf_counter() - started) * 1000
        predictions.append({**row, **estimate, "reference": row["view"],
                            "predicted": estimate["view"], "milliseconds": elapsed})
        if examples[row["view"]] < 4:
            name = f"{row['view']}-{examples[row['view']] + 1}.jpg"
            # Draw full frames to show the annotation crop in actual context.
            estimate["reference_view"] = row["view"]
            save_image(output / name, draw(image, estimate))
            examples[row["view"]] += 1
    (output / "predictions.json").write_text(json.dumps(predictions, indent=2))
    fields = ("sequence", "frame", "track", "alpha", "reference", "predicted", "front_score", "rear_score", "milliseconds")
    with (output / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(predictions)
    return predictions


def report(output, predictions, video):
    counts = Counter((row["reference"], row["predicted"]) for row in predictions)
    end_views = [row for row in predictions if row["reference"] in {"front", "rear"}]
    decisions = [row for row in end_views if row["predicted"] in {"front", "rear"}]
    correct = sum(row["predicted"] == row["reference"] for row in decisions)
    sequences = len({row["sequence"] for row in predictions})
    lines = [
        "# Vehicle inspection baseline", "",
        f"Evaluated {len(predictions)} annotated KITTI crops from {sequences} dashcam sequences. These are close-car view estimates against KITTI's annotated orientation. Ground-truth car boxes are supplied for this measurement.", "",
        "| Reference view | Predicted front | Predicted rear | Ambiguous | Unknown |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in ("front", "rear", "side"):
        stats = [counts[label, prediction] for prediction in ("front", "rear", "ambiguous", "unknown")]
        lines.append("| " + " | ".join(map(str, [label, *stats])) + " |")
    lines.extend([
        "", f"The model made an end decision on {len(decisions)}/{len(end_views)} front and rear crops. "
        f"{correct}/{len(end_views)} were correctly identified, including abstentions in the denominator.",
        f"On side views, unsupported end calls can trigger a premature plate attempt. "
        f"The model made {counts['side', 'front'] + counts['side', 'rear']} such calls "
        f"on {sum(row['reference']=='side' for row in predictions)} side crops.",
        f"Median parts inference was {median(row['milliseconds'] for row in predictions[1:]):.1f} ms per crop on CPU. "
        "The first call is excluded from timing.", "",
        "View labels use the sign and magnitude of sin(KITTI alpha). Samples with values between -0.55 and 0.55 are grouped as side views. "
        "The selected sample contains one crop per track within each view. An individual car may appear in more than one view. "
        "This is a sample benchmark and does not establish performance on aerial inspections.", "",
        "[KITTI Tracking source](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) · "
        "[Vehicle part model](https://huggingface.co/datasets/liokingo/shapenet-cars-textured-renders) · "
        "[Plate detector](https://ankandrew.github.io/open-image-models/latest/reference/)", "",
        "See the annotated samples, metrics.csv, and predictions.json for individual observations.", "",
    ])
    if video is not None:
        reference = json.loads((ROOT / "data/kitti-demo.json").read_text())["frames"]
        predicted = json.loads((video / "frames.json").read_text())
        if len(reference) != len(predicted):
            raise ValueError("Demo output and reference must have the same frame count")
        matched = sum(result.get("vehicle_box") is not None and iou(result["vehicle_box"], truth["box"]) >= .5
                      for result, truth in zip(predicted, reference, strict=True))
        states = Counter(row["status"] for row in predicted)
        lines.extend([
            "## Selected-car tracking replay", "",
            f"The selected target overlaps the annotated vehicle at IoU ≥ 0.50 in {matched}/{len(reference)} consecutive frames.",
            f"Capture gate opened on {states['capture_ready']}/{len(reference)} frames. The clip has no plate-box or plate-text annotations, so capture readiness is a system output rather than a measured plate-detection score.",
            "Recorded states are shown below.", "",
            *[f"- {state} — {count} frames" for state, count in sorted(states.items())], "",
        ])
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--demo-results", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    predictions = score(args.output, ROOT / "data/kitti-eval.json")
    report(args.output, predictions, args.demo_results)
    print(args.output / "REPORT.md")


if __name__ == "__main__":
    main()
