"""Convert the pinned DroneVehicle RGB *train* split to an Ultralytics OBB dataset.

All five source categories are merged into one `vehicle` class, matching the
evaluation target. Images containing horizontal boxes or degenerate polygons are
excluded whole (same rule as the evaluation manifests). A seeded fraction of the
train split is held out only for training-time monitoring; the official
validation split stays untouched for benchmark evaluation.
"""
import argparse
from collections import Counter
import json
import random
from zipfile import BadZipFile, ZipFile

from benchmark.prepare import ROOT, digest
from benchmark.prepare_dronevehicle import REVISION, parse_objects

URL = f'https://huggingface.co/datasets/McCheng/DroneVehicle/resolve/{REVISION}/train.zip'
SHA256 = 'd22eccae518728352b40bb758b383e64db2b1b38e3d8c5d14406724dc869614f'
WIDTH, HEIGHT = 840, 712
# Train-only label typos (validation parsing stays strict). Unknown names exclude the image.
TYPOS = {b'<name>feright</name>': b'<name>feright car</name>', b'<name>truvk</name>': b'<name>truck</name>'}


def yolo_line(polygon):
    coords = []
    for x, y in polygon:
        coords += [min(max(x / WIDTH, 0.), 1.), min(max(y / HEIGHT, 0.), 1.)]
    return '0 ' + ' '.join(f'{v:.6f}' for v in coords)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--monitor-fraction', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='data/dronevehicle-yolo')
    args = parser.parse_args()
    archive = ROOT / 'data/raw/dronevehicle-train.zip'
    if not archive.exists():
        raise SystemExit(f'Download {URL} to {archive} first')
    if digest(archive) != SHA256:
        raise ValueError('Archive SHA256 differs from pinned mirror LFS digest')
    out = ROOT / args.output
    if out.exists():
        raise SystemExit(f'{out} exists; remove it or choose another --output')
    eligible, excluded, classes, fixes = {}, Counter(), Counter(), Counter()
    with ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if not (name.startswith('train/trainlabel/') and name.endswith('.xml')):
                continue
            xml = z.read(name)
            for wrong, right in TYPOS.items():
                if wrong in xml:
                    fixes[wrong.decode()] += 1
                    xml = xml.replace(wrong, right)
            try:
                objects = parse_objects(xml)
            except ValueError as error:
                if str(error) == 'Degenerate quadrilateral':
                    excluded['invalid_polygon'] += 1
                elif str(error).startswith('Unknown source category'):
                    excluded['unknown_class'] += 1
                else:
                    raise
                continue
            if objects is None:
                excluded['contains_horizontal_box'] += 1
                continue
            eligible[name.rsplit('/', 1)[-1].removesuffix('.xml')] = objects
        keys = sorted(eligible)
        monitor = set(random.Random(args.seed).sample(keys, round(len(keys) * args.monitor_fraction)))
        for split in ('train', 'monitor'):
            (out / 'images' / split).mkdir(parents=True)
            (out / 'labels' / split).mkdir(parents=True)
        written = Counter()
        for key in keys:
            split = 'monitor' if key in monitor else 'train'
            try:
                image = z.read(f'train/trainimg/{key}.jpg')
            except BadZipFile:  # Corrupt member inside the pinned upstream archive.
                excluded['corrupt_image_in_archive'] += 1
                continue
            written[split] += 1
            (out / 'images' / split / f'{key}.jpg').write_bytes(image)
            (out / 'labels' / split / f'{key}.txt').write_text(
                ''.join(yolo_line(o['polygon']) + '\n' for o in eligible[key]))
            classes.update(o['source_class'] for o in eligible[key])
    (out / 'dataset.yaml').write_text(
        f'path: {out}\ntrain: images/train\nval: images/monitor\nnames:\n  0: vehicle\n')
    summary = {'source': URL, 'archive_sha256': SHA256, 'eligible': len(keys), 'excluded': dict(excluded),
               'train_images': written['train'], 'monitor_images': written['monitor'],
               'label_typo_fixes': dict(fixes),
               'objects_by_source_class': dict(classes), 'seed': args.seed,
               'note': 'Monitor split is a random frame sample from train (not site-disjoint); '
                       'use only for training curves. Evaluate on the official validation split.'}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
