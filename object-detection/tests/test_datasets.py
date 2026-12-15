"""Regression checks on the real prepared fixtures; skipped before downloads."""
import json
from pathlib import Path
import pytest
from benchmark.prepare import ROOT


def load(name):
    path = ROOT / 'data' / name / 'manifest.json'
    if not path.exists():
        pytest.skip('Run benchmark.prepare first')
    return json.loads(path.read_text())


def test_dota_vehicle_class_mapping():
    dataset = load('dota8')
    targets = [obj for image in dataset['images'] for obj in image['objects']]
    assert len(dataset['images']) == 8
    assert len(targets) == 4
    assert {obj['source_class'] for obj in targets} == {10}
    assert 'training' in dataset['training_overlap'].lower()


def test_vedai_original_corner_order():
    dataset = load('vedai')
    first = next(image for image in dataset['images'] if image['id'] == '00000000')
    assert first['objects'][0]['source_class'] == 2
    assert first['objects'][0]['polygon'] == [[277., 502.], [303., 498.], [304., 508.], [279., 511.]]
