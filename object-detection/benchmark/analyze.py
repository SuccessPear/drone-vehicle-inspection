"""Re-score saved predictions by illumination band and collect runs into one table.

Bands use the mean grayscale of the image interior (100 px DroneVehicle border removed):
dark < 30 <= dim < 80 <= bright. Thresholds were fixed from the brightness histogram before
looking at any per-band score.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2

from benchmark.metrics import evaluate
from benchmark.prepare import ROOT

BANDS = (('dark', 0, 30), ('dim', 30, 80), ('bright', 80, 256))


def band_of(path):
    gray = cv2.imread(str(ROOT / path), cv2.IMREAD_GRAYSCALE)
    mean = float(gray[100:-100, 100:-100].mean())
    return next(name for name, low, high in BANDS if low <= mean < high)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='+', help='Result directories produced by benchmark.run')
    parser.add_argument('--dataset', default='dronevehicle-val-all')
    parser.add_argument('--output', required=True, help='CSV path')
    parser.add_argument('--confidence', type=float, default=0.25)
    args = parser.parse_args()
    rows, bands = [], None
    for run in map(Path, args.runs):
        summary = json.loads((run / 'summary.json').read_text())
        manifest = json.loads((run / 'manifests' / f'{args.dataset}.json').read_text())
        if bands is None:
            bands = {r['id']: band_of(r['image']) for r in manifest['images']}
        latency = {(r['model'], r['dataset']): r['mean_latency_ms'] for r in summary['results']}
        for result in summary['results']:
            if result['dataset'] != args.dataset:
                continue
            model = result['model']
            predictions = json.loads((run / model / args.dataset / 'predictions.json').read_text())
            row = {'run': run.name, 'model': model, 'latency_ms': round(latency[(model, args.dataset)], 2)}
            for band in ('all',) + tuple(name for name, _, _ in BANDS):
                images = [r for r in manifest['images'] if band == 'all' or bands[r['id']] == band]
                ids = {r['id'] for r in images}
                metrics = evaluate(images, [p for p in predictions if p['image_id'] in ids], args.confidence)
                row[f'{band}_images'] = len(images)
                for key in ('ap50', 'ap50_95', 'precision', 'recall', 'f1'):
                    value = metrics[key]
                    row[f'{band}_{key}'] = None if value is None else round(100 * value, 2)
                if band == 'all':
                    row['axis_mae_deg'] = metrics.get('axis_mae_deg')
                    row['car_recall'] = round(100 * metrics['source_class_recall'].get('car', 0), 2)
            rows.append(row)
            print(row['model'], row['all_ap50'], row['dark_ap50'], row['dim_ap50'], row['bright_ap50'], flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {output}')


if __name__ == '__main__':
    main()
