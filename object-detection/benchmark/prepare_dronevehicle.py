"""Prepare a seeded RGB/OBB sample from a pinned DroneVehicle mirror."""
import argparse
from collections import Counter
from io import BytesIO
import json
import random
import xml.etree.ElementTree as ET
from zipfile import ZipFile
from PIL import Image
from benchmark.prepare import ROOT, download, digest, save_manifest
from benchmark.metrics import hull

REVISION = '947bd13f002857eb79a3e5b4feb2c6aca453ade7'
URL = f'https://huggingface.co/datasets/McCheng/DroneVehicle/resolve/{REVISION}/val.zip'
SHA256 = '043b7944ebb8ce076c1e5cfd37c33de6a59a9f62cf47c0f028387f703d4f5250'


def parse_objects(xml):
    root = ET.fromstring(xml)
    objects = []
    for obj in root.findall('object'):
        name = obj.findtext('name', '').strip().lower().replace('_', ' ').replace('feright', 'freight')
        if name not in {'car', 'truck', 'bus', 'van', 'freight car'}:
            raise ValueError(f'Unknown source category: {name}')
        polygon = obj.find('polygon')
        if polygon is None:
            return None  # Exclude whole image, never silently drop vehicles.
        points = [[float(polygon.findtext(f'x{i}')), float(polygon.findtext(f'y{i}'))] for i in range(1, 5)]
        hull(points)
        objects.append({'polygon': points, 'source_class': name, 'ignore': obj.findtext('difficult', '0') == '1'})
    return objects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--name', default='dronevehicle', help='Manifest/data folder name under data/')
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit must be positive')
    archive = download(URL, ROOT / 'data/raw/dronevehicle-val.zip')
    if digest(archive) != SHA256:
        raise ValueError('Archive SHA256 differs from pinned mirror LFS digest')
    destination = ROOT / 'data' / args.name / 'images'
    labels = ROOT / 'data' / args.name / 'labels'
    destination.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    eligible, excluded = {}, Counter()
    with ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if not (name.startswith('val/vallabel/') and name.endswith('.xml')):
                continue
            try:
                objects = parse_objects(z.read(name))
            except ValueError as error:
                # Invalid convex quadrilaterals cannot be scored by this evaluator.
                if str(error) != 'Degenerate quadrilateral':
                    raise
                excluded['invalid_polygon'] += 1
                continue
            if objects is None:
                excluded['contains_horizontal_box'] += 1
                continue
            key = name.rsplit('/',1)[-1].removesuffix('.xml')
            eligible[key] = objects
        if args.limit > len(eligible):
            raise ValueError(f'Only {len(eligible)} eligible images')
        selected = sorted(random.Random(args.seed).sample(sorted(eligible), args.limit))
        records = []
        for key in selected:
            image_bytes = z.read(f'val/valimg/{key}.jpg')
            with Image.open(BytesIO(image_bytes)) as im:
                if im.size != (840, 712):
                    raise ValueError(f'Unexpected image size {im.size}')
            path = destination / f'{key}.jpg'
            path.write_bytes(image_bytes)
            label_path = labels / f'{key}.xml'
            label_path.write_bytes(z.read(f'val/vallabel/{key}.xml'))
            records.append({'id': key, 'image': str(path.relative_to(ROOT)), 'objects': eligible[key],
                            'annotation_sha256': digest(label_path)})
    metadata = {
        'source': 'https://github.com/VisDrone/DroneVehicle', 'download_url': URL,
        'mirror_revision': REVISION, 'archive_sha256': SHA256,
        'split': f'validation RGB, seeded random sample of {args.limit} polygon-only eligible images; seed={args.seed}',
        'eligible_images': len(eligible), 'excluded_images': dict(excluded), 'sampling_seed': args.seed,
        'annotation_type': 'oriented', 'car_class': 'car',
        'training_overlap': 'DroneVehicle not declared in the DOTA pretrained checkpoints; no claim that all upstream pretraining exposure is known',
        'target': 'car, truck, bus, van, freight car merged to road vehicle',
        'limitations': 'Subset, not official benchmark protocol. Excludes whole images containing horizontal boxes or degenerate polygons. Includes day/night imagery; original 100px white borders retained, coordinates unchanged. Visual spot checks do not guarantee annotation completeness.',
    }
    save_manifest(args.name, records, metadata)
    print('Eligible:', len(eligible), 'Excluded:', dict(excluded), flush=True)
    print('Targets:', dict(Counter(o['source_class'] for r in records for o in r['objects'])), flush=True)

if __name__ == '__main__':
    main()
