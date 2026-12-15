"""Download original datasets and write pixel-coordinate polygon manifests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://downloads.greyc.fr/vedai/'
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.cache/ultralytics'))


def download(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        print(f'Downloading {url}', flush=True)
        temporary = destination.with_suffix(destination.suffix + '.part')
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as out:
            shutil.copyfileobj(response, out)
        temporary.replace(destination)
    return destination


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_manifest(name, records, metadata):
    dest = ROOT / 'data' / name / 'manifest.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    for record in records:
        record['sha256'] = digest(ROOT / record['image'])
    dest.write_text(json.dumps({'name': name, **metadata, 'images': records}, indent=2))
    print(f'{dest}: {len(records)} images', flush=True)


def vedai(limit):
    """Stream the first archive volume; stop after a bounded RGB sample."""
    annotations = download(BASE + 'Annotations512.tar', ROOT / 'data/raw/Annotations512.tar')
    output = ROOT / 'data/vedai/images'
    output.mkdir(parents=True, exist_ok=True)
    labels = {}
    with tarfile.open(annotations) as archive:
        for member in archive:
            stem = Path(member.name).stem
            if member.isfile() and stem.isdigit():
                rows = archive.extractfile(member).read().decode().splitlines()
                objects = []
                for row in rows:
                    values = row.split()
                    if not values:
                        continue
                    if len(values) != 14:
                        raise ValueError(f'Unexpected VEDAI annotation: {row}')
                    cls = int(values[3])
                    points = [[float(values[6+i]), float(values[10+i])] for i in range(4)]
                    # Road motor vehicles, not passenger-car-only. Other classes are
                    # explicitly excluded and their false road-vehicle detections count.
                    if cls in {1, 2, 5, 9, 11}:
                        objects.append({'polygon': points, 'source_class': cls, 'ignore': False})
                labels[stem] = objects
    existing = sorted(output.glob('*_co.png'))
    if len(existing) < limit:
        url = BASE + 'Vehicules512.tar.001'
        print(f'Streaming up to {limit} RGB images from {url}', flush=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            with tarfile.open(fileobj=response, mode='r|') as archive:
                for member in archive:
                    name = Path(member.name).name
                    if member.isfile() and name.endswith('_co.png'):
                        dest = output / name
                        with dest.open('wb') as out:
                            shutil.copyfileobj(archive.extractfile(member), out)
                        print(f'  {name}', flush=True)
                        if len(list(output.glob('*_co.png'))) >= limit:
                            break
    images = sorted(output.glob('*_co.png'))[:limit]
    if len(images) < limit:
        raise RuntimeError('First archive volume exhausted; reduce --limit or import a full local dataset.')
    records = []
    for path in images:
        key = path.stem.split('_')[0]
        if key not in labels:
            raise ValueError(f'Missing annotation for {path}')
        records.append({'id': key, 'image': str(path.relative_to(ROOT)), 'objects': labels[key]})
    save_manifest('vedai', records, {
        'source': BASE, 'split': 'first-volume convenience sample; not official test split',
        'annotation_type': 'oriented', 'training_overlap': 'Not declared in DOTA pretrained checkpoints; not guaranteed absent from all pretraining',
        'target': 'road motor vehicles: car(1), truck(2), camping car(5), van(9), pickup(11)',
        'limitations': '512px aerial imagery, not drone-specific; nonrandom small sample; no official VEDAI protocol claim',
        'annotation_sha256': digest(annotations),
    })


def dota8():
    from PIL import Image
    import ultralytics
    import yaml
    schema_path = Path(ultralytics.__file__).parent / 'cfg/datasets/dota8.yaml'
    schema = yaml.safe_load(schema_path.read_text())
    vehicle_ids = {int(k) for k, v in schema['names'].items() if v.replace('-', ' ') in {'small vehicle', 'large vehicle'}}
    if len(vehicle_ids) != 2:
        raise ValueError('Unexpected DOTA class schema')
    url = 'https://github.com/ultralytics/assets/releases/download/v0.0.0/dota8.zip'
    path = download(url, ROOT / 'data/raw/dota8.zip')
    target = ROOT / 'data/raw/dota8_extracted'
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            dest = (target / member.filename).resolve()
            if not dest.is_relative_to(target.resolve()):
                raise ValueError('Unsafe archive path')
        archive.extractall(target)
    records = []
    for image in sorted(target.glob('**/images/*/*')):
        if image.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
            continue
        label = Path(str(image).replace('/images/', '/labels/')).with_suffix('.txt')
        if not label.exists():
            raise ValueError(f'Missing labels: {label}')
        with Image.open(image) as im:
            width, height = im.size
        objects = []
        for row in label.read_text().splitlines():
            values = row.split()
            if int(values[0]) in vehicle_ids:
                if len(values) != 9:
                    raise ValueError(f'Unexpected YOLO OBB label: {row}')
                points = [[float(values[1+2*i])*width, float(values[2+2*i])*height] for i in range(4)]
                objects.append({'polygon': points, 'source_class': int(values[0]), 'ignore': False})
        records.append({'id': image.stem, 'image': str(image.relative_to(ROOT)), 'objects': objects})
    save_manifest('dota8', records, {
        'source': url, 'split': 'dota8 train + validation (8 images); includes training examples; smoke test only', 'annotation_type': 'oriented',
        'training_overlap': 'Includes DOTA training examples; all checkpoints DOTA-pretrained. SMOKE TEST ONLY',
        'target': 'small-vehicle + large-vehicle merged to road vehicle proxy',
        'vehicle_annotations_complete': False,
        'limitations': 'Tiny pipeline check; converted labels do not preserve original difficult flags. KNOWN INCOMPLETE VEHICLE LABELS: P0861__1024__0___1648 shows many cars but labels only boats/harbors; reported vehicle recall omits these misses and is not a valid actual vehicle recall estimate.',
        'archive_sha256': digest(path),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['vedai', 'dota8', 'all'], default='all')
    parser.add_argument('--limit', type=int, default=48)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error('--limit must be positive')
    if args.dataset in {'dota8', 'all'}:
        dota8()
    if args.dataset in {'vedai', 'all'}:
        vedai(args.limit)

if __name__ == '__main__':
    main()
