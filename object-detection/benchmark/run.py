"""Run pretrained OBB detectors and save auditable reports and overlays."""
import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.cache/ultralytics'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
import cv2
import numpy as np
import torch
from ultralytics import RTDETR, YOLO
from benchmark.metrics import axis, evaluate, hull
from benchmark.prepare import digest


def rectangle(xmin, ymin, xmax, ymax):
    return [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]]


def enclosing_rectangle(polygon):
    points = np.asarray(polygon)
    xmin, ymin = points.min(axis=0).tolist()
    xmax, ymax = points.max(axis=0).tolist()
    return rectangle(xmin, ymin, xmax, ymax)


def load_detector(spec, weights, config, device):
    backend = spec.get('backend', 'yolo-obb')
    size = spec.get('image_size', config['image_size'])
    requested = spec.get('prediction_classes', config['prediction_classes'])
    names = {name.replace('-', ' ').lower() for name in requested}

    if backend == 'rfdetr-medium':
        from rfdetr import RFDETRMedium

        model = RFDETRMedium(pretrain_weights=str(weights), device='cpu' if device == 'cpu' else f'cuda:{device}')
        if not names <= {name.lower() for name in model.class_names}:
            raise ValueError(f'Unknown RF-DETR classes: {requested}')

        def predict(image):
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = model.predict(rgb, threshold=config['confidence_floor'],
                                   shape=(size, size), include_source_image=False)
            if not len(result):
                return []
            return [(rectangle(*box.tolist()), float(score), str(label))
                    for box, score, label in zip(result.xyxy, result.confidence, result.data['class_name'])
                    if str(label).lower() in names]

        return predict

    if backend not in {'yolo-obb', 'yolo', 'rtdetr'}:
        raise ValueError(f'Unknown model backend: {backend}')
    oriented = backend == 'yolo-obb'
    task = 'obb' if oriented else 'detect'
    model = RTDETR(str(weights)) if backend == 'rtdetr' else YOLO(str(weights), task=task)
    if model.task != task:
        raise ValueError(f'{backend} requires a {task} checkpoint')
    classes = [key for key, value in model.names.items() if value.replace('-', ' ').lower() in names]
    if len(classes) != len(names):
        raise ValueError(f'Unknown requested classes: {requested}')
    settings = dict(imgsz=size, conf=config['confidence_floor'], iou=config['nms_iou'],
                    max_det=config['max_detections'], classes=classes, device=device, verbose=False)

    def predict(image):
        result = model.predict(image, **settings)[0]
        boxes = result.obb if oriented else result.boxes
        if boxes is None:
            raise ValueError(f'Model returned no {task} result container')
        coordinates = boxes.xyxyxyxy if oriented else boxes.xyxy
        polygons = coordinates.cpu().tolist()
        if not oriented:
            polygons = [rectangle(*box) for box in polygons]
        return [(polygon, score, model.names[int(cls)])
                for polygon, score, cls in zip(polygons, boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist())]

    return predict


def horizontal_dataset(dataset):
    return {**dataset, 'evaluation_geometry': 'horizontal', 'images': [
        {**record, 'objects': [{**obj, 'polygon': enclosing_rectangle(obj['polygon'])}
                              for obj in record['objects']]}
        for record in dataset['images']]}


def overlay(image, record, predictions, destination, threshold, *, show_axis=True):
    canvas = image.copy()
    for obj in record['objects']:
        points = np.rint(hull(obj['polygon'])).astype(np.int32)
        color = (140, 140, 140) if obj.get('ignore') else (0, 220, 0)
        cv2.polylines(canvas, [points], True, color, 2)
    for prediction in predictions:
        if prediction['score'] < threshold:
            continue
        points = np.rint(hull(prediction['polygon'])).astype(np.int32)
        cv2.polylines(canvas, [points], True, (0, 140, 255), 2)
        if show_axis:
            angle, _ = axis(prediction['polygon'])
            center = points.mean(axis=0)
            radians = np.deg2rad(angle)
            vector = np.array([np.cos(radians), np.sin(radians)]) * 12
            cv2.line(canvas, tuple(np.rint(center-vector).astype(int)), tuple(np.rint(center+vector).astype(int)), (255, 255, 0), 1)
        x, y = points.min(axis=0)
        cv2.putText(canvas, f"{prediction['score']:.2f}", (max(0, x), max(12, y)), cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 140, 255), 1)
    banner = np.zeros((40, canvas.shape[1], 3), dtype=np.uint8)
    legend = 'GT: green | predictions: orange'
    if show_axis:
        legend += ' | axis: cyan (no front/rear)'
    cv2.putText(banner, legend, (5, 24), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
    if not cv2.imwrite(str(destination), np.vstack([banner, canvas])):
        raise OSError(f'Could not write {destination}')


def report(output, results, config, datasets, environment, errors):
    def fmt(value):
        return 'N/A' if value is None else f'{100*value:.2f}'
    horizontal = config.get('box_mode') == 'horizontal'
    geometry = 'horizontal-box' if horizontal else 'oriented-box'
    lines = [f'# Aerial vehicle {geometry} benchmark', '',
             f"Generated: {environment['timestamp']}", '',
             '**Scope:** merged road-vehicle detection, not passenger-car classification. DOTA small/large vehicle classes are proxies. No model is trained by this benchmark.', '',
             ('Ground-truth polygons and YOLO OBB predictions are converted to their enclosing horizontal rectangles. DETR and standard YOLO boxes are used directly. This run evaluates vehicle detection only.' if horizontal else
              'OBB axes have 180-degree ambiguity. They describe the vehicle axis in the image.'), '',
             *(['**DOTA8 warning:** Known incomplete vehicle labels: these scores do not measure actual vehicle recall; use only as a smoke test.', ''] if any(d['name'] == 'dota8' for d in datasets) else []),
             '## Results', '',
             'AP, precision and recall are percentages. Rows must be compared within the same dataset.', '',
             '| Dataset | Model | Images | GT | AP50 | AP50–95 | Precision | Recall | F1 | FP/image | Axis MAE ° | ms/image |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        m = r['metrics']
        angle = 'N/A' if m['axis_mae_deg'] is None else f"{m['axis_mae_deg']:.2f}"
        lines.append(f"| {r['dataset']} | {r['model']} | {m['images']} | {m['ground_truth']} | {fmt(m['ap50'])} | {fmt(m['ap50_95'])} | {fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['f1'])} | {m['fp_per_image']:.2f} | {angle} | {r['mean_latency_ms']:.1f} |")
    lines += ['', '## Checkpoints and input settings', '',
              '| Model | Reported training | Input size setting | Vehicle labels |',
              '|---|---|---:|---|']
    for spec in config['models']:
        classes = ', '.join(spec.get('prediction_classes', config['prediction_classes']))
        lines.append(f"| {spec['name']} | {spec['training']} | {spec.get('image_size', config['image_size'])} | {classes} |")
    if horizontal:
        lines += ['', 'Scores compare these checkpoints with their configured preprocessing and training backgrounds. The COCO checkpoints offer a closer comparison of DETR and YOLO.']
    lines += ['', '## Dataset provenance and limits', '']
    for dataset in datasets:
        lines += [f"### {dataset['name']}", '', f"- Source: {dataset.get('source', 'user supplied')}",
                  f"- Split: {dataset.get('split', 'unspecified')}", f"- Target: {dataset.get('target', 'unspecified')}",
                  f"- Training exposure: {dataset.get('training_overlap', 'unknown')}",
                  f"- Limitations: {dataset.get('limitations', 'unspecified')}", '']
    car_classes = {d['name']: str(d.get('car_class', '1' if d['name'] == 'vedai' else '')) for d in datasets}
    if any(car_classes.values()):
        lines += ['## Passenger-car recall', '',
                  'Recall of annotated cars using generic vehicle predictions, not car-specific AP or classification accuracy. Confidence threshold is fixed, not tuned on this sample.', '']
        for r in results:
            car_class = car_classes.get(r['dataset'])
            if car_class:
                m = r['metrics']
                lines.append(f"- {r['dataset']} / {r['model']}: {fmt(m['source_class_recall'].get(car_class))}% over {m['source_class_counts'].get(car_class, 0)} cars.")
    lines += ['', '## Evaluation method', '',
              '- Exact convex polygon intersection/union, one-to-one confidence-ordered matching, single merged target class.',
              '- AP uses 101 recall levels, separately rematched at IoU 0.50:0.05:0.95. This is a custom evaluator, not official COCO/DOTA evaluation.',
              f"- AP prediction floor: {config['confidence_floor']}; precision/recall/F1 and overlays: confidence >= {config['report_confidence']}, IoU >= 0.50.",
              f"- Ultralytics detection cap: {config['max_detections']}. NMS IoU setting when applicable: {config['nms_iou']}. DETR uses each checkpoint's decoder output limits.",
              ('- Axis MAE is unavailable for horizontal evaluation.' if horizontal else
               '- Axis MAE measures the undirected image-plane axis on true positives with ground-truth aspect ratio of at least 1.2.'),
              '- Timing covers preprocessing, inference, prediction extraction and GPU synchronization. File reading, warmup, plotting and metric calculation occur outside the timer. Batch size 1, FP32.',
              '- No threshold tuning was performed. Small convenience samples are exploratory; DOTA8 is only a smoke test. Use held-out sites/flights for a final decision.',
              '', '## Artifacts', '',
              '- Each model/dataset folder contains predictions.json and annotated images/. Green = ground truth, orange = prediction.' + ('' if horizontal else ' Cyan = undirected axis.'),
              '- summary.json contains checkpoint hashes, environment, configuration and metrics; metrics.csv provides spreadsheet-friendly results.',
              '- manifests/ contains the exact evaluated image list, image hashes, annotations and provenance.', '', '## Environment', '',
              '```json', json.dumps(environment, indent=2), '```', '']
    if errors:
        lines += ['## Failed runs', '', *[f"- {e['model']}: {e['error']}" for e in errors], '']
    (output / 'REPORT.md').write_text('\n'.join(lines))
    (output / 'summary.json').write_text(json.dumps({'config': config, 'environment': environment, 'results': results, 'errors': errors}, indent=2))
    flat = []
    for r in results:
        flat.append({'dataset': r['dataset'], 'model': r['model'], **{k: v for k, v in r['metrics'].items() if not isinstance(v, dict)}, 'mean_latency_ms': r['mean_latency_ms']})
    if flat:
        with (output / 'metrics.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/benchmark.json')
    parser.add_argument('--output', help='New output directory; existing directories are rejected')
    parser.add_argument('--device', help='auto, cpu, or GPU index such as 0')
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    if args.device:
        config['device'] = args.device
    box_mode = config.get('box_mode', 'oriented')
    if box_mode not in {'oriented', 'horizontal'}:
        parser.error('box_mode must be oriented or horizontal')
    horizontal = box_mode == 'horizontal'
    if not horizontal and any(spec.get('backend', 'yolo-obb') != 'yolo-obb' for spec in config['models']):
        parser.error('Horizontal-box detectors require box_mode=horizontal')
    output = Path(args.output) if args.output else ROOT / 'results' / datetime.now().strftime('%Y%m%d-%H%M%S')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'manifests').mkdir()
    datasets = []
    for name in config['datasets']:
        path = ROOT / name
        dataset = json.loads(path.read_text())
        if not dataset['images']:
            raise ValueError(f'Empty manifest: {name}')
        ids = set()
        for record in dataset['images']:
            if record['id'] in ids:
                raise ValueError('Duplicate image IDs in manifest')
            ids.add(record['id'])
            image_path = ROOT / record['image']
            if digest(image_path) != record['sha256']:
                raise ValueError(f'Image hash mismatch: {image_path}')
            for obj in record['objects']:
                hull(obj['polygon'])
        if horizontal:
            dataset = horizontal_dataset(dataset)
        datasets.append(dataset)
        (output / 'manifests' / f"{dataset['name']}.json").write_text(json.dumps(dataset, indent=2))
    device = config.get('device', 'auto')
    if device == 'auto':
        device = '0' if torch.cuda.is_available() else 'cpu'
    environment = {'timestamp': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
                   'torch': torch.__version__, 'ultralytics': importlib.metadata.version('ultralytics'),
                   'opencv': cv2.__version__, 'numpy': np.__version__, 'device': device,
                   'gpu': torch.cuda.get_device_name(int(device)) if device != 'cpu' else None}
    if any(spec.get('backend') == 'rfdetr-medium' for spec in config['models']):
        try:
            environment['rfdetr'] = importlib.metadata.version('rfdetr')
        except importlib.metadata.PackageNotFoundError:
            environment['rfdetr'] = None
    cuda_device = torch.device(f'cuda:{device}') if device != 'cpu' else None
    results, errors = [], []
    for spec in config['models']:
        try:
            print(f"Loading {spec['name']}", flush=True)
            weights = ROOT / 'models' / spec['weights']
            predict = load_detector(spec, weights, config, device)
            checkpoint_hash = digest(weights)
            for dataset in datasets:
                directory = output / spec['name'] / dataset['name']
                (directory / 'images').mkdir(parents=True)
                predictions, timings = [], []
                first = cv2.imread(str(ROOT / dataset['images'][0]['image']))
                if first is None:
                    raise ValueError('Unreadable warmup image')
                for _ in range(2):
                    predict(first)
                for index, record in enumerate(dataset['images']):
                    image = cv2.imread(str(ROOT / record['image']))
                    if image is None:
                        raise ValueError(f"Unreadable image: {record['image']}")
                    if cuda_device is not None:
                        torch.cuda.synchronize(cuda_device)
                    start = time.perf_counter()
                    detections = predict(image)
                    if cuda_device is not None:
                        torch.cuda.synchronize(cuda_device)
                    timings.append(1000 * (time.perf_counter()-start))
                    current = []
                    for polygon, score, label in detections:
                        if horizontal:
                            polygon = enclosing_rectangle(polygon)
                            if polygon[0][0] == polygon[1][0] or polygon[0][1] == polygon[3][1]:
                                continue  # Clipping may collapse boxes outside the image.
                        item = {'image_id': record['id'], 'polygon': polygon, 'score': score, 'source_class': label}
                        if not horizontal:
                            item['axis_deg_mod180'] = axis(polygon)[0]
                        current.append(item)
                    predictions.extend(current)
                    if index < config['save_images']:
                        overlay(image, record, current, directory / 'images' / f"{index:04d}.jpg",
                                config['report_confidence'], show_axis=not horizontal)
                (directory / 'predictions.json').write_text(json.dumps(predictions, indent=2))
                metrics = evaluate(dataset['images'], predictions, config['report_confidence'], measure_axis=not horizontal)
                results.append({'model': spec['name'], 'dataset': dataset['name'], 'training': spec['training'],
                                'checkpoint_sha256': checkpoint_hash, 'metrics': metrics,
                                'mean_latency_ms': float(np.mean(timings)), 'per_image_latency_ms': timings})
                report(output, results, config, datasets, environment, errors)
                print(f"{spec['name']} / {dataset['name']}: {metrics}", flush=True)
            del predict
            if device != 'cpu':
                torch.cuda.empty_cache()
        except Exception as error:
            errors.append({'model': spec['name'], 'error': repr(error)})
            report(output, results, config, datasets, environment, errors)
            print(f"FAILED {spec['name']}: {error}", flush=True)
    report(output, results, config, datasets, environment, errors)
    print(f'Report: {output / "REPORT.md"}', flush=True)
    if errors:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
