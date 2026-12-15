import pytest
from benchmark.prepare_dronevehicle import parse_objects


def test_preserves_polygon_and_normalizes_freight_name():
    xml = '<annotation><object><name>feright_car</name><difficult>1</difficult><polygon><x1>10</x1><y1>20</y1><x2>30</x2><y2>20</y2><x3>30</x3><y3>60</y3><x4>10</x4><y4>60</y4></polygon></object></annotation>'
    assert parse_objects(xml) == [{'polygon': [[10.,20.],[30.,20.],[30.,60.],[10.,60.]], 'source_class': 'freight car', 'ignore': True}]


def test_horizontal_annotation_excludes_whole_image():
    assert parse_objects('<annotation><object><name>car</name><bndbox><xmin>1</xmin></bndbox></object></annotation>') is None


def test_unknown_class_is_not_silently_discarded():
    with pytest.raises(ValueError, match='Unknown source category'):
        parse_objects('<annotation><object><name>unexpected</name></object></annotation>')
