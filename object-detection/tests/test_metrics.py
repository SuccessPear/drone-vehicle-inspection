import cv2
import numpy as np
import pytest
from benchmark.metrics import axis_error, evaluate, polygon_iou


def box(angle=0, center=(20, 20)):
    return cv2.boxPoints((center, (20, 6), angle)).tolist()


def record(objects):
    return [{'id': 'one', 'objects': objects}]


def prediction(polygon, score=.9):
    return {'image_id': 'one', 'polygon': polygon, 'score': score}


def test_rotated_iou_and_axis():
    assert polygon_iou(box(37), box(37)) == pytest.approx(1, abs=1e-5)
    assert polygon_iou(box(), box(center=(100, 100))) == 0
    assert polygon_iou(box(), box(90)) < .2
    assert axis_error(box(2), box(178)) == pytest.approx(4, abs=1e-4)
    assert axis_error(box(), box(180)) == pytest.approx(0, abs=1e-4)


def test_perfect_and_duplicates():
    truth = record([{'polygon': box(), 'source_class': 1}])
    perfect = evaluate(truth, [prediction(box())])
    assert perfect['ap50_95'] == pytest.approx(1)
    duplicate = evaluate(truth, [prediction(box()), prediction(box(), .8)])
    assert duplicate['tp'] == 1 and duplicate['fp'] == 1
    assert duplicate['precision'] == .5
    assert duplicate['source_class_recall']['1'] == 1


def test_misses_and_empty_images():
    truth = record([{'polygon': box()}])
    result = evaluate(truth, [])
    assert result['ap50'] == 0 and result['fn'] == 1
    empty = evaluate(record([]), [prediction(box())])
    assert empty['ap50'] is None and empty['fp'] == 1


def test_thresholds_and_ignored_regions():
    truth = record([{'polygon': box()}, {'polygon': box(center=(100,100)), 'ignore': True}])
    result = evaluate(truth, [prediction(box(), .1), prediction(box(center=(100,100)))])
    assert result['ap50'] == pytest.approx(1)
    assert result['tp'] == 0 and result['fp'] == 0 and result['fn'] == 1


def test_false_positive_rank_lowers_ap():
    truth = record([{'polygon': box()}])
    result = evaluate(truth, [prediction(box(center=(100,100)), .99), prediction(box(), .9)])
    assert result['ap50'] == pytest.approx(.5)


def test_reject_degenerate_and_unknown_image():
    with pytest.raises(ValueError):
        polygon_iou([[0,0]]*4, box())
    with pytest.raises(ValueError):
        evaluate(record([]), [{'image_id': 'missing', 'polygon': box(), 'score': .9}])
