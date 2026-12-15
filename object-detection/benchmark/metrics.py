"""Single-class exact polygon IoU, greedy matching and 101-point AP.

This is a documented custom evaluator, not the official DOTA/COCO evaluator.
"""
import math
import cv2
import numpy as np


def hull(polygon):
    points = np.asarray(polygon, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError('Expected four finite xy points')
    result = cv2.convexHull(points).reshape(-1, 2)
    if len(result) != 4 or cv2.contourArea(result) <= 0:
        raise ValueError('Degenerate quadrilateral')
    return result


def polygon_iou(a, b):
    a, b = hull(a), hull(b)
    intersection = max(0., float(cv2.intersectConvexConvex(a, b)[0]))
    union = cv2.contourArea(a) + cv2.contourArea(b) - intersection
    return min(1., intersection / union) if union > 0 else 0.


def axis(polygon):
    points = cv2.boxPoints(cv2.minAreaRect(hull(polygon)))
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    edge = edges[int(np.argmax(lengths))]
    angle = math.degrees(math.atan2(float(edge[1]), float(edge[0]))) % 180
    ratio = float(lengths.max() / max(lengths.min(), 1e-8))
    return angle, ratio


def axis_error(a, b):
    difference = abs(axis(a)[0] - axis(b)[0]) % 180
    return min(difference, 180 - difference)


def match(records, predictions, threshold, min_conf=0.):
    by_id = {r['id']: r for r in records}
    if len(by_id) != len(records):
        raise ValueError('Duplicate image IDs')
    if any(p['image_id'] not in by_id for p in predictions):
        raise ValueError('Prediction references unknown image')
    used = {key: set() for key in by_id}
    rows = []
    for prediction in sorted(predictions, key=lambda p: -p['score']):
        if prediction['score'] < min_conf:
            continue
        key = prediction['image_id']
        objects = by_id[key]['objects']
        candidates = [(polygon_iou(prediction['polygon'], obj['polygon']), i)
                      for i, obj in enumerate(objects) if not obj.get('ignore') and i not in used[key]]
        overlap, index = max(candidates, default=(0., -1))
        if index >= 0 and overlap >= threshold:
            used[key].add(index)
            rows.append((1, 0, prediction, objects[index]))
        elif any(obj.get('ignore') and polygon_iou(prediction['polygon'], obj['polygon']) >= threshold for obj in objects):
            continue
        else:
            rows.append((0, 1, prediction, None))
    return rows


def average_precision(rows, total):
    if total == 0:
        return None
    if not rows:
        return 0.
    tp = np.cumsum([r[0] for r in rows])
    fp = np.cumsum([r[1] for r in rows])
    recall = tp / total
    precision = tp / np.maximum(tp + fp, 1)
    return float(np.mean([precision[recall >= level].max(initial=0.) for level in np.linspace(0, 1, 101)]))


def evaluate(records, predictions, confidence=.25, *, measure_axis=True):
    total = sum(not o.get('ignore') for r in records for o in r['objects'])
    ap = [average_precision(match(records, predictions, t), total) for t in np.linspace(.5, .95, 10)]
    rows = match(records, predictions, .5, confidence)
    tp, fp = sum(r[0] for r in rows), sum(r[1] for r in rows)
    recall = tp / total if total else None
    precision = tp / (tp + fp) if tp + fp else 0.
    errors = [axis_error(r[2]['polygon'], r[3]['polygon']) for r in rows
              if measure_axis and r[0] and axis(r[3]['polygon'])[1] >= 1.2]
    counts = {}
    for r in records:
        for obj in r['objects']:
            if not obj.get('ignore'):
                key = str(obj.get('source_class', 'vehicle'))
                counts[key] = counts.get(key, 0) + 1
    source_recall = {key: sum(r[0] and str(r[3].get('source_class', 'vehicle')) == key for r in rows) / count for key, count in counts.items()}
    return {'images': len(records), 'ground_truth': total, 'predictions_at_conf': tp + fp,
            'ap50': ap[0], 'ap50_95': float(np.mean(ap)) if total else None,
            'precision': precision, 'recall': recall,
            'f1': 2*precision*recall/(precision+recall) if recall is not None and precision+recall else 0.,
            'tp': tp, 'fp': fp, 'fn': total-tp, 'fp_per_image': fp / len(records) if records else 0.,
            'axis_mae_deg': float(np.mean(errors)) if errors else None, 'axis_matches': len(errors),
            'source_class_recall': source_recall, 'source_class_counts': counts}
